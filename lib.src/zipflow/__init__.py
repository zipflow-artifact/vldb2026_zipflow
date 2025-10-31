import ctypes
import os
import sys
import time
import importlib
import platform as pf

from importlib.metadata import version as get_version
version = '0.1'

def device_type():
  from .lib import zipflow_lib as zipflow_lib
  return zipflow_lib.backend

def init():
  if hasattr(init, '_'):
    return
  init._ = True

  import torch
  torch_version = torch.version.__version__

  from torch import _tensor_str
  _str_cpu = _tensor_str._str
  _tensor_str._str = lambda self, *args, **kwargs: _str_cpu(self.contiguous().cpu(), *args, **kwargs)

  import_succ = True
  try:
    from .lib import zipflow_backend
  except ImportError:
    try:
      import zipflow_backend
    except:
      try:
        with open(f"{os.environ['LIB_ROOT']}/lib/torch_build.txt", 'r') as fp:
          build_version = fp.read().strip()
      except:
        build_version = '<not installed>'
      import_succ = False

  if not import_succ:
    raise

  device.DEVICE_OPS = torch.ops.zipflow_ops
  device.DEVICE_NAME = zipflow_backend.get_device()

  def sync(target=None):
    target = target or device()
    if target.type == device().type:
      device.DEVICE_OPS.control(1)
    elif target.type == 'cuda':
      import torch
      torch.cuda.synchronize()

  device.synchronize = sync

  torch.zipflow = device

  import atexit
  atexit.register(lambda *_: device.DEVICE_OPS.control(0))
  torch.perform = perform

def perform(fn, num_runs=10, verbose=True, text='Anonymous', cugraph=False):
  init()
  outputs = fn()
  outputs = [] if outputs is None else outputs
  outputs = [outputs] if type(outputs) not in (tuple, list) else outputs
  if verbose:
    print()
    for i, x in enumerate(outputs):
      print(f'Output{i}: shape = {x.shape}, values = {x.flatten()}')

  import torch
  if cugraph:
    for i in range(3):
      fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
      fn()
    torch.cuda.synchronize()
    fn = g.replay

  if num_runs <= 0:
    outputs = fn()
    outputs = fn()
    t_estim = wait()
    outputs = fn()
    t_estim = wait() - t_estim
    num_runs = min(1000, max(1, int(2 / max(t_estim, 1e-6))))

  if not torch.cuda.is_available():
    with profile():
      for i in range(num_runs):
        fn()
  else:
    from torch.profiler import profile, record_function, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
      with record_function("model_inference"):
        for i in range(num_runs):
          fn()
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=100))

  device.DEVICE_OPS.control(2)
  for i in range(num_runs):
    fn()
  cost = device.DEVICE_OPS.control(2) / num_runs
  if verbose:
    print('Function Latency for %s = %.8lf sec\n' % (text, cost))
  return max(cost, 1e-6)


def device():
  init()
  return device.DEVICE_NAME

__this_module__ = sys.modules[__name__]

def from_npy(path, device=None):
  init()
  if device is None:
    device = __this_module__.device()
  elif isinstance(device, str):
    import torch
    device = torch.device(device)

  if path.endswith('.safetensors'):
    from safetensors import safe_open
    device = device.type if device.index is None else f'{device.type}:{device.index}'
    with safe_open(path, framework="pt", device=device) as f:
      return dict([(x, f.get_tensor(x)) for x in f.keys()])
  if path.endswith('.pt'):
    import torch
    return torch.load(path, map_location=device)

  import torch, numpy as np
  x = np.load(path)
  if device == 'cpu':
    return torch.tensor(x, device='cpu').pin_memory()
  elif device == 'cpu-unpin':
    return torch.tensor(x, device='cpu')
  else:
    return torch.tensor(x, device=device)

def to_npy(x, path):
  if path.endswith('.safetensors'):
    from safetensors.torch import save_file
    return save_file(x, path)
  if path.endswith('.pt'):
    import torch
    return torch.save(x, path)

  import numpy as np
  return np.save(path, x.cpu().numpy())


class OpClass:
  op_dict = {}

  def __getattr__(self, name: str):
    addr = id(name)
    if addr not in OpClass.op_dict:
      init()
      c_ptr = ctypes.create_string_buffer(name.encode('utf-8'), len(name))

      import torch
      @torch.compiler.disable(recursive=True)
      def handler(*args, extra=[], out=-1):
        if not isinstance(out, int):
          args, out = list(args) + [out], len(args)
        return device.DEVICE_OPS.custom(ctypes.addressof(c_ptr), len(name), args, extra, out)
      handler.c_ptr = c_ptr
      OpClass.op_dict[addr] = handler
    return OpClass.op_dict[addr]

os.environ['LIB_ROOT'] = os.path.dirname(os.path.abspath(__file__))
ops = OpClass()
os.environ['DYLD_LIBRARY_PATH'] = os.environ.get('DYLD_LIBRARY_PATH', '') + ':' + os.path.join(os.environ['LIB_ROOT'], 'lib')

def control(id):
  init()
  device.DEVICE_OPS.control(id)

def wait(**kwargs):
  init()
  import torch
  torch.zipflow.synchronize(**kwargs)
  return time.perf_counter()

def profile(disabled=False):
  init()
  class Prof():
    def __enter__(self):
      if disabled:
        return
      device.DEVICE_OPS.control(3)

    def __exit__(self, type, value, trace):
      if disabled:
        return
      try:
        device.DEVICE_OPS.control(3)
      except:
        pass
  return Prof()


class ExtClass:
  ext_dict = {}

  def __getattr__(self, name: str):
    addr = id(name)
    if addr not in ExtClass.ext_dict:
      try:
        py_mod = importlib.import_module(f'extensions.{name}')
      except ModuleNotFoundError:
        py_mod = importlib.import_module(f'zipflow.extensions.{name}')
      ExtClass.ext_dict[addr] = py_mod.F
    return ExtClass.ext_dict[addr]

ext = ExtClass()

def export(ir='', inputs=[], **kwargs):
  from zipflow.utils.export import export_module
  fmod = export_module(ir=ir, inputs=inputs, **kwargs)
  if fmod is None:
    return fmod
  fname = fmod['name']
  return getattr(ops, fmod['name'])

def download(file_name, link=None, is_zip=False):
  import requests

  if not os.path.exists(file_name) and link is not None:
    dirname = os.path.dirname(file_name) or '.'
    try:
      os.makedirs(dirname)
    except FileExistsError:
      pass
    origin_name = file_name if not is_zip else f'{file_name}.zip'
    with open(origin_name, "wb") as fp:
      response = requests.get(link, stream=True)
      total_length = response.headers.get('content-length')

      if total_length is None:
        fp.write(response.content)
      else:
        dl = 0
        total_length = int(total_length)
        for data in response.iter_content(chunk_size=4096):
          dl += len(data)
          fp.write(data)
          done = int(50 * dl / total_length)
          sys.stdout.write("\rDownloading %s [%s%s]" % (origin_name, '=' * done, ' ' * (50-done)) )
          sys.stdout.flush()

    if is_zip:
      import zipfile, io
      with open(origin_name, 'rb') as fp:
        z = zipfile.ZipFile(fp)
        z.extractall('.')
    print()
  else:
    print(f'Loading datafile `{file_name}` from local disk ..')
  return file_name

try:
  if pf.system() == 'Linux' and int(os.environ.get('VMEM', 0)) >= 1:
    allocator = f"{os.environ['LIB_ROOT']}/lib/libmanaged_alloc-{pf.machine()}.so"
    if os.path.exists(allocator):
      import torch
      new_alloc = torch.cuda.memory.CUDAPluggableAllocator(allocator, 'managed_alloc', 'managed_free')
      torch.cuda.memory.change_current_allocator(new_alloc)
except:
  pass
