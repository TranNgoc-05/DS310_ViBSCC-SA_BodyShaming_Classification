.PHONY: install test demo clean-demo

install:
	pip install -e ".[all,dev]"

test:
	pytest -q

# Dry run of the WHOLE pipeline on whatever is in data/raw/data.csv + data/gold/gold.csv
# with fake models (no API key, no cost). Results go to runs_mock/.
demo:
	labeler --mock validate
	labeler --mock split-gold
	labeler --mock run  --run-id dev_v1 --input data/gold/dev.csv
	labeler --mock eval --run-id dev_v1 --gold  data/gold/dev.csv
	labeler --mock run  --run-id main
	labeler --mock merge --run-id main
	labeler --mock review-export --run-id main
	labeler --mock qc-sample --run-id main
	labeler --mock export --run-id main
	labeler --mock status --run-id main

clean-demo:
	rm -rf runs_mock data/gold/dev.csv data/gold/test.csv
