.PHONY: validate split test

validate:
	python3 scripts/validate.py

split:
	python3 scripts/validate.py --split

test:
	python3 -m unittest discover -s tests -v
