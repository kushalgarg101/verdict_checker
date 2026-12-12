# Grounded or not

A Python CLI that checks an AI support answer against a reference document. It returns a `supported` or `unsupported` verdict for each claim. An unsupported claim may conflict with the reference or introduce a detail the reference never establishes.

## Run

With `uv` installed, run the demo from the repository root.

```sh
uv run --python 3.12 --extra model checker.py demo
```

The demo runs the three examples below and a two-case deadline check. The expected final line is `5/5 cases matched`. The first run downloads about 3.1 GB of model weights. The checker runs locally on the CPU without an API key.

To check your own UTF-8 text files and get JSON output, run the following.

```sh
uv run --python 3.12 --extra model checker.py check policy.txt answer.txt
```

## Three examples

The [fictional workshop policy](examples.json) allows transfers up to two hours before the workshop. It requires at least 24 hours' notice for standard cancellations and gives no transfer price.

| Case | AI answer | Expected verdict |
| --- | --- | --- |
| Supported | “Customers can transfer a booking to another person up to two hours before the workshop.” | **Supported.** The policy gives this deadline. |
| Unsupported | “Customers can cancel a standard booking up to two hours before the workshop.” | **Unsupported.** The rule for standard cancellations requires 24 hours' notice. |
| Mixed | “Customers can transfer a booking to another person up to two hours before the workshop, but transfers are free.” | The transfer deadline is **supported**. The price claim is **unsupported**. |

## How it works

[checker.py](checker.py) splits the answer at sentence boundaries and common clause breaks. For deadlines written in recognizable forms, [deadlines.py](deadlines.py) matches the action, item, and event to a policy rule, converts both times to minutes, and applies the comparison. It returns the policy sentence and calculation. For other claims, [MiniCheck](https://aclanthology.org/2024.emnlp-main.499/) reads the full reference and gives a support score. A score above `0.5` yields `supported`.

## Tests

```sh
uv run --no-project --python 3.12 -m unittest -v
```

The unit tests require no model download. They run the three core fixtures with an exact-match baseline and check deadline boundaries and fallback. The default demo also runs the real model. In the deadline pair, the same three-hour cancellation is supported under a two-hour minimum and unsupported under a 24-hour minimum.

## One thing I’d change

I’d improve how the deadline checker identifies which policy sentences affect a claim. Adding an unrelated sentence about reception hours made it hand a valid rescheduling claim to MiniCheck, which rejected it. I’d test that improvement with paired examples where an unrelated detail leaves the verdict unchanged and an applicable exception changes it.
