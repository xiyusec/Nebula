.PHONY: validate split test ci

validate:
	python3 scripts/validate.py

split:
	python3 scripts/validate.py --split

test:
	python3 -m unittest discover -s tests -v

ci: test validate
