# Reports

Reports cited by catalog checks and by the documentation: sampled real-data checks, plus two benchmarks (`encodings`
on real episodes, `stream-sizes` on a synthetic dataset). Not training data. A check's report is what makes a release
[`sampled`](../docs/catalog.md#evidence); the [release table](../docs/catalog.md#releases) lists the reports each
release cites.

Each file is kept as its script wrote it, with local paths replaced by placeholders: `<DATA_ROOT>` is the dataset
mirror, `<PROJECT_ROOT>` the checkout and `<HOST>` the machine. The [scripts index](../scripts/README.md) names the
script that writes each report; newer reports also name it in their header. Five early reports (`local-smoke`,
`remaining-smoke`, `robocasa-repair-smoke`, `cortex-behavior-smoke`, `cortex-robotwin-demo-smoke`) were written by
scripts no longer in the repository; they stay because checks cite them.
