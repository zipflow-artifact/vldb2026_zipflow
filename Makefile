main:
	docker build -t zipflow .
	docker run -it --rm --ipc=host --net=host --shm-size=8g --ulimit memlock=-1 --ulimit stack=67108864 --gpus=all -v /:/host -w /host$(shell pwd) zipflow bash || true

