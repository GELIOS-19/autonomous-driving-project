.PHONY: all

conda-create:
	conda env create --file ./environment/environment.yml --prefix ./environment/.conda

conda-update:
	conda env update --file ./environment/environment.yml

carla-start:
	UID=$$(id -u) GID=$$(id -g) \
	docker compose run --rm carla

carla-gui:
	xhost +
	docker exec $$(docker ps -aqf 'ancestor=carlasim/carla:0.9.16' | head -n1) bash CarlaUE4.sh -nosound

carla-term:
	docker exec -it $$(docker ps -aqf 'ancestor=carlasim/carla:0.9.16' | head -n1) bash

docker-down:
	docker compose down

docker-cleanup:
	docker container prune

