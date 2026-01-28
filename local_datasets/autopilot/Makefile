SHELL := /bin/bash
.PHONY: all check-num-rows verify-synced

check-num-rows:
	@echo "Counting files under ./data"
	@echo -n "rgb:          " ; find data -type f -path '*/rgb/*' -iregex '.*\.\(png\|jpg\|jpeg\)$$' | wc -l
	@echo -n "lidar:        " ; find data -type f -path '*/lidar/*' -iname '*.npy' | wc -l
	@echo -n "measurements: " ; find data -type f -path '*/measurements/*' \( -iname '*.json' -o -iname '*.json.gz' \) | wc -l
	@echo -n "depth:        " ; find data -type f -path '*/depth/*' \( -iname '*.png' -o -iname '*.npy' \) | wc -l
	@echo -n "semantics:    " ; find data -type f -path '*/semantics/*' -iname '*.png' | wc -l
	@echo -n "topdown:      " ; find data -type f -path '*/topdown/*' -iname '*.png' | wc -l
	@echo -n "label_raw:    " ; find data -type f -path '*/label_raw/*' \( -iname '*.json' -o -iname '*.json.gz' \) | wc -l
	@echo -n "TOTAL files:  " ; find data -type f | wc -l

download-data:
	python3 ./downloader.py

build-splits:
	python3 ./build_splits.py

run-tests:
	python3 ./tests.py