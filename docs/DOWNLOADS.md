# Download and review the analysis

Start with the repository README and professor overview; no installation or GitHub invitation is needed to read this public repository.

The reviewer and quick-review ZIP below contain the **original 68-slice snapshot**. The newer [maximum-projection reference study](REFERENCE_STUDY_RESULTS.md) is published as code, English documentation, and [aggregate summaries](../results/reference_study/). Its raw references and full offline exports remain private; generate a reference reviewer locally with the [reference workflow](MANUAL_REFERENCE.md). The complete repository ZIP includes the new code and summaries as well as the historical snapshot.

- [Interactive reviewer](https://github.com/yh0728-hhe/fiber-waviness-analysis/blob/main/report/review.html?raw=1): download the HTML and open it in Safari or Chrome. It is self-contained and embeds seven representative slices. This compact viewer includes automatic-QC and needs-review paths; the complete snapshot retains excluded paths.
- [Quick-review ZIP](https://github.com/yh0728-hhe/fiber-waviness-analysis/blob/main/downloads/fiber-waviness-quick-review.zip?raw=1): reviewer, selected CSV tables, figures, and interpretation notes.
- [Complete repository ZIP](https://github.com/yh0728-hhe/fiber-waviness-analysis/archive/refs/heads/main.zip): all tracked analysis outputs, all 68 derived-image sets, source code, and validation records. This is the same as Code → Download ZIP.

The full candidate table and coordinate JSON are losslessly compressed. To restore them after downloading or cloning:

```bash
python unpack_snapshot.py
```

The helper checks the original bytes against SHA-256 values. The interactive report and compact CSVs do not require unpacking or Python.

Passing automatic QC is not expert confirmation of a biological fiber. Read the validation limitations before interpreting measurements.
