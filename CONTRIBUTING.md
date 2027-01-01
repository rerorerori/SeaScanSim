# Contributing

Bug reports are the most useful contribution: give the version, the smallest scene that shows the problem, what you got and what you
expected, and why.

For code:

1. `pip install -e ".[examples,test]"`
2. Add a test whose expected value comes from a formula, geometry or an independent program, not from an earlier run.
3. Run `pytest tests/quick`, and the full `pytest` if you touched an engine. Both engines have to agree.
4. `ruff check .`

New physical values need a source that others can look up. Write **assumed** or **fitted** where that is what they are. A model without
independent support goes behind a switch in `Experimental` and stays off.

Do not add recordings, positions or settings that you may not publish, or code under a licence that does not fit MIT.
