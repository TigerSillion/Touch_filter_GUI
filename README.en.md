# Touch Filter GUI — Put touch-count spikes, lag and decisions on the same plot

[简体中文](README.md) | English

When debugging capacitive touch, it is tempting to see a rough measurement trace, smooth it, and call the problem solved. But the product needs to register a press when the user actually presses, and release when the user lets go. A visually attractive curve can preserve interference, move an outlier to the following sample, or erase a perfectly genuine short press. This repository is a compact PC-side experiment bench for that problem: overlay the untouched input column and several filtered versions from a CSV, then adjust the parameters and examine the trade-off.

This is a **Python / PyQt5 / Matplotlib offline analysis tool**, not a live microcontroller acquisition utility. No CTSU register driver, board schematic, or EMC test stand is included. The repository also preserves measurement exports from 2024 and processed CSV/XLSX tables. Throughout this guide, archived records are kept separate from the new, independently calculated offline examples. The application's About dialog identifies it as version 1.0.

## Get the application running

| Component | What is actually in this repository |
| --- | --- |
| GUI | [touch_filter_gui.py](touch_filter_gui.py), Chinese-language PyQt5 controls, Matplotlib canvas and eight selectable filters |
| Lightweight entry point | [touch_filter_plot.py](touch_filter_plot.py), a command-line single-column plot and filter |
| Dependencies | [requirements.txt](requirements.txt): NumPy ≥ 1.21.0, pandas ≥ 1.3.0, matplotlib ≥ 3.4.0, SciPy ≥ 1.7.0, PyQt5 ≥ 5.15.0 |
| Environment smoke check | [test_qt.py](test_qt.py): creates a 300×200 test window with a button; it does not test filtering, CSV parsing or integration with the Matplotlib Qt backend |

You need Python 3 and a desktop display environment. This repo does not pin a Python minor release or a dependency lock file. These Windows PowerShell commands use a separate environment to avoid disrupting an existing development setup:

```powershell
git clone https://github.com/TigerSillion/Touch_filter_GUI.git
cd Touch_filter_GUI
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_qt.py
.\.venv\Scripts\python.exe touch_filter_gui.py
```

On Linux/macOS, use `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and run both entry scripts with that interpreter. Qt needs a desktop display service. If a Qt platform plugin or backend fails, first check that test_qt opens a window, then check the Matplotlib Qt5 backend. The source requests Microsoft YaHei ([startup and imports](touch_filter_gui.py#L7-L45)); missing fonts on a non-Windows system may affect Chinese legends without implying that the data is incorrect.

### A first comparison

1. In 文件 (File) → 加载CSV文件 (Load CSV), select [CS_100k-230MHz_3_filter.csv](CS_100k-230MHz_3_filter.csv). Its first line is already a column header. The first waveform is selected by default.
2. In 波形选择 (Waveform selection), select `config01:Button00:Measurement Value`. You can also display `B+T` as a threshold reference, but when applying filters, select the measurement alone to avoid filtering the threshold and status bits themselves.
3. In the available filters panel, select moving average, median and EMA. Start with 5, 5 and 0.1 respectively, then click 应用选中的滤波器 (Apply selected filters). The app appends named result channels from the selected source column and automatically selects them; it retains the original. Before applying again, check which channels are still selected, or the next run may filter the already-derived columns, too.
4. Compare the same interval. Picking a waveform (5-pixel tolerance) shows the sample coordinates and opens a style menu for color, line type, width and highlighting. Derived labels are grouped by source and filter type. Some axis/style paths are incompletely wired in the current source; see the notes below.
5. To start fresh with the unmodified set of columns, reload the original CSV. **Clear all filters only deselects filter choices and clears active_filters; it does not remove result columns already appended to the DataFrame.** There is no connected Save CSV action in the GUI.

![Actual data flow from CSV to independent result channels](docs/images/data-flow.svg)

Original source-derived workflow diagram, not a screenshot of the application.

## Not every CSV starts with a column header

The [load_csv method](touch_filter_gui.py#L1401-L1472) calls `pd.read_csv(filename)` directly. It is not a specialized QE log parser. This repository happens to contain two kinds of CSV.

| File (actual parse of the pinned source) | Data rows × columns | Handling |
| --- | ---: | --- |
| [4000V_100K_20240416_2MHz.csv](4000V_100K_20240416_2MHz.csv) | 32,826 × 14 | First six lines contain timestamp, Configurations and Logs; skip the preamble |
| [CS_100k-30MHz_2.csv](CS_100k-30MHz_2.csv) | 39,865 × 14 | Same six-line preamble |
| [4000V_100K_20240416_filter.csv](4000V_100K_20240416_filter.csv) | 27,267 × 12 | Header in first line; some filtered values blank |
| [CS_100k-230MHz_3 - 副本.csv](CS_100k-230MHz_3%20-%20%E5%89%AF%E6%9C%AC.csv) | 83,363 × 7 | Header in first line; fourth column is unnamed |
| [CS_100k-230MHz_3_filter.csv](CS_100k-230MHz_3_filter.csv) | 83,363 × 11 | Header in first line, includes archived processed channels |
| [CS_100k-230MHz_3_filter.xlsx](CS_100k-230MHz_3_filter.xlsx) | One worksheet, 83,364 rows including header | Historical Excel file, not a GUI input; sheet XML contains no formula cells |

In the first two logs the CSV header is line seven. The configuration lists Button00 (TS05) and Slider00 (TS15, TS14, TS13, TS12, TS01), but all slider-related data columns in these two archived records contain '-' placeholders rather than valid numbers. No slider-position analysis is possible from them. pandas disambiguates a second Threshold header as Threshold.1 and blank headers as Unnamed: n. The processed CSVs also contain blanks, startup zeros and columns holding only a parameter value; not every column is a sensor waveform.

Convert the raw export into a **separate** clean file without overwriting the original. This example selects the six usable button channels. Inspect the export format before using it:

```python
from pathlib import Path
import pandas as pd

src = Path("4000V_100K_20240416_2MHz.csv")
rows = src.read_text(encoding="utf-8-sig").splitlines()
header = rows.index("Logs:") + 1
d = pd.read_csv(src, skiprows=header, na_values=["-"])
cols = ["config01:Button00:Measurement Value", "Reference Value",
        "Threshold", "Touch ON/OFF Difference", "Hysteresis", "Status"]
d = d[cols].apply(pd.to_numeric, errors="coerce")
assert not d.isna().any().any(), "Inspect missing measurements; do not silently fill with zero"
d.to_csv("button_clean.csv", index=False)
```

For CS_100k-30MHz_2.csv, replace Reference Value with Baseline. Other logs may have a different preamble; do not blindly hard-code six skipped lines. The current GUI uses the sample index on its x-axis. It does not infer acquisition cadence or sweep timing from a filename. Names containing “4000V” or “CS_100k-230MHz” alone do not establish the actual injection level, frequency, sensor state or EMC compliance.

## Raw count is not the whole story: baseline, delta and status

The measurement is typically tens of thousands of counts. For a touch decision, the interesting value is how far it has moved away from the baseline.

Consider the first sample of CS_100k-230MHz_3_filter.csv (data row index 0, excluding the header):

| Field | Value | Meaning |
| --- | ---: | --- |
| Measurement Value | 46,610 | Capacitive touch measurement count, not a voltage |
| Baseline | 46,464 | Reference count at this sample |
| Threshold | 800 | Recorded delta threshold |
| Touch ON/OFF Difference | 146 | 46,610 − 46,464 |
| B+T | 47,264 | 46,464 + 800 |
| Hysteresis / Status | 10 / 0 | Recorded hysteresis parameter and status |

Overlay B+T on the raw count trace to see when it crosses a boundary. Yet crossing that line **does not mean that the MCU immediately reports ON**; event timing may depend on historical filtering, consecutive decisions and other firmware rules. This repository lacks the original firmware state-machine settings and an independent physical press marker, so it cannot establish that implementation.

Across all five CSVs, every valid Button delta equals Measurement − Baseline/Reference, for respectively 32,826, 39,865, 27,267, 83,363 and 83,363 rows. The original and processed 230 MHz CSVs agree on every value in their six common fields (83,363 × 6 = 500,178 values); B+T is also exactly Baseline + Threshold on every row. These are distributions of **one archived sequence**, not independent trials or false-positive rates:

| File | Delta minimum/maximum (counts) | Threshold range | Rows with Status=1 |
| --- | ---: | ---: | ---: |
| 4000V 2MHz | −537 / 6,346 | fixed 800 | 886 / 32,826 |
| CS 30MHz | −7,983 / 9,730 | 800–47,000 | 19,749 / 39,865 |
| 4000V filter | −32,828 / 34,696 | 288–17,184 | 177 / 27,267 |
| CS 230MHz original/processed | −15,536 / 13,683 | 400–800 | 2,371 / 83,363 |

The 4000V processed file has a different row count from the similarly named 2MHz file; no one-to-one alignment is assumed. Threshold changes over the records, so a fixed delta of 800 is not an appropriate event threshold for every sample. A single press can occupy many rows, and the proportion of Status=1 rows is not a false-touch probability or detection rate.

### Follow an actual archived crossing

![Archived CS measurement and historical processed channels against threshold](docs/images/archived-threshold.svg)

This original chart redraws data row indices 43,774–43,821 of the public 230 MHz processed CSV. In this interval, Baseline = 46,775, Threshold = 800 and B+T = 47,575.

| Signal | First row in this excerpt greater than 47,575 | Relative to raw crossing |
| --- | ---: | ---: |
| Measurement Value | 43,789 | 0 |
| Average_4 | 43,790 | +1 |
| Recorded Status changes from 0 to 1 | 43,792 | +3 |
| MEDIAN_9 | 43,793 | +4 |
| IIR_8 | 43,795 | +6 |

The contiguous Status=1 interval runs from 43,792 through 43,975, 184 rows. This example shows that the choice of processing changes threshold timing and that the recorded status does not switch on every raw crossing immediately. Acquisition cadence is unknown: +6 samples is not necessarily +6 ms. The interval might be a physical press or interference; no independent ground truth is supplied.

The three archived output columns reveal their actual numerical rules when verified across the entire sequence:

- MEDIAN_9: first eight values are zero; thereafter the value is the median of the most recent nine measurements (83,363 of 83,363 including startup).
- Average_4: first three values are blank; the rest equal the floor of the mean of the latest four measurements (83,360 of 83,360).
- IIR_8: initialized at zero; each subsequent value matches `floor((7*y[n-1]+x[n])/8)` (83,362 of 83,362).
- The sole sheet of the spreadsheet has no formula cells in its XML; these rules were independently verified against the recorded numerical values, not retrieved as Excel source formulas.

**These archived columns have different window alignment, padding and initialization from the GUI's present NumPy/SciPy implementations.** Similar filter names do not establish equivalent output.

## Eight filters, eight ways to lose or retain information

The actual algorithms live in [TouchFilter](touch_filter_gui.py#L290-L354), with default widget values in [the GUI parameter panel](touch_filter_gui.py#L676-L808) and validation/fallback in [get_filter_params](touch_filter_gui.py#L995-L1165).

| Menu / Python method | Initial parameter | Actual behavior |
| --- | --- | --- |
| Moving average / moving_average | N=5 | `np.convolve(x, ones(N)/N, 'same')`; centered, zero-padded, consumes future samples. If N is greater than input length, result is longer and assigning it to the DataFrame fails |
| Median / median_filter | N=5 | `scipy.signal.medfilt`; centered, zero-padded. Isolated spikes can vanish, but insufficient genuine event samples in the window can disappear as well |
| EMA / exponential_moving_average | α=0.1 | `y[0]=x[0]; y[n]=αx[n]+(1−α)y[n−1]`; causal and history-dependent, but zeros_like inherits the input dtype |
| Butterworth / butterworth_filter | fc=5 Hz, fs=60 Hz, order=3 | Wn=fc/(fs/2)=1/6; butter design plus forward-backward filtfilt; not a causal single-pass MCU IIR |
| Savitzky–Golay / savitzky_golay | N=5, polyorder=2 | savgol_filter local polynomial; smoothing can retain shape but may overshoot or produce negative sidelobes |
| Threshold / threshold_filter | threshold=100 counts | If `abs(x[n]−x[n−1])>threshold`, outputs the previous raw x[n−1], not the previous filtered result or a clipped limit |
| Rate limit / rate_limit_filter | max_rate=10 counts/sample | Uses adjacent raw-sample difference; if exceeded, output is prior y plus/minus max_rate, otherwise raw x is copied. Not a strict output slew-rate bound |
| Group average / group_average_filter | 6 samples per group | Sorts, removes largest and smallest, takes the mean. Replaces only the first N−2 positions, leaving the last two original values; groups shorter than 4 are left alone |

For a five-sample moving average wholly within a stable plateau, a constant stays constant. But the padding and samples on both sides change dynamic behavior: if a 100-count pulse arrives at index 4, the offline result is already 20 counts at index 2. This is not anticipation by hardware; it is an offline centered window looking two samples into the future. A firmware moving average may instead use only the current and preceding N−1 samples; with N=5 and uniform sampling, its linear-region group delay is two samples.

For a floating-point EMA with α=0.1, a 100-count step from y0=0 leaves an error proportional to 0.9 raised to the sample count. It takes ceil(log(0.1)/log(0.9)) = 22 updates to reach 90% of the final value. At a hypothetical 60 Hz, that would be about 0.367 s, not a measurement of this repository's physical sampling cadence. Also note that the GUI code uses `np.zeros_like(data)`, which inherits integer dtype. Given [0,5,5,5] and α=0.1, integer output stays at [0,0,0,0], while floating-point output is [0,0.5,0.95,1.355]. Define rounding, scaling and representation before migrating to a microcontroller.

![Synthetic isolated 100-count pulse compared across source filters](docs/images/pulse-response.svg)

The nine-sample input is synthetic floating-point data: [0,0,0,0,100,0,0,0,0]. The current TouchFilter class was separately extracted and executed offline, producing:

| Method | Nine-point output |
| --- | --- |
| Raw | 0, 0, 0, 0, 100, 0, 0, 0, 0 |
| Mean 5 | 0, 0, 20, 20, 20, 20, 20, 0, 0 |
| Median 5 | 0, 0, 0, 0, 0, 0, 0, 0, 0 |
| EMA 0.1 | 0, 0, 0, 0, 10, 9, 8.1, 7.29, 6.561 |
| Threshold 20 (synthetic parameter) | 0, 0, 0, 0, 0, 100, 0, 0, 0 |
| Rate 10 | 0, 0, 0, 0, 10, 0, 0, 0, 0 |

The threshold result deserves special attention. At sample 4 it sees the upward jump and substitutes x[3]=0. At sample 5 it sees the downward jump and substitutes x[4]=100, moving the spike one sample to the right. In another counterexample [0,100,100,100,0,0] with max_rate=10, output is [0,10,100,100,90,0]. Once consecutive raw input stops changing, the code simply copies the raw value; output jumps from 10 to 100. A strict output slew limiter would compare x[n] with y[n−1] and clamp that difference, not blindly copy this implementation.

Group averaging has a similarly subtle detail. For [10,50,20,30,40,100], sorting and discarding 10 and 100 leaves a mean of 35. The actual result is [35,35,35,35,40,100], not six copies of 35. In `filtered[i:i+len(group)]`, len(group) is already reduced by two. If a design needs to remove both group-ending extremes, define the intended streaming/offline behavior before altering that implementation.

## Is the GUI comparing filters in parallel or cascading them?

Inspect the key lines of [apply_selected_filters](touch_filter_gui.py#L830-L963), with validation and error handling omitted:

```python
raw_data = self.waveform_data.raw_data[column].values
# for filter_type, params in active_filters:
filter_method = getattr(TouchFilter, filter_type, None)
filtered_data = filter_method(raw_data.copy(), **params)
self.waveform_data.raw_data[new_column_name] = filtered_data
```

Each selected filter starts from its own copy of the same source array. Checking median, moving average and EMA simultaneously therefore adds three comparison channels, not Median → Mean → EMA. A derived column is named source_filterChineseName, adding _1, _2 to resolve duplicate names. Its inherited color is darkened by a factor of 0.7, line width multiplied by 1.2, and it is highlighted by default (drawing multiplies highlighted width by an additional 1.5). It is also added to the waveform selection menu.

[WaveformData.apply_cascade_filters](touch_filter_gui.py#L167-L189) implements sequential result=F(result), but the current main GUI Apply action does not invoke it. To chain a filter manually, first apply median alone, deselect the original and other outputs, select only the derived *_中值滤波 column, then enable EMA alone and apply. Or write a Python experiment that explicitly passes each stage's output to the next stage. Record order and initial conditions, rather than inferring the cascade from similar function names.

## Command line: quickly plot a column without Qt

[The CLI script](touch_filter_plot.py) supports raw, moving_avg, median, ema and butter. The default column name is Diff, which is not the name of the actual archived delta column, so specify the real name:

```powershell
.\.venv\Scripts\python.exe touch_filter_plot.py "CS_100k-230MHz_3_filter.csv" --column "Touch ON/OFF Difference" --filter raw
.\.venv\Scripts\python.exe touch_filter_plot.py "CS_100k-230MHz_3_filter.csv" --column "Touch ON/OFF Difference" --filter median --window 9
.\.venv\Scripts\python.exe touch_filter_plot.py "CS_100k-230MHz_3_filter.csv" --column "Touch ON/OFF Difference" --filter ema --alpha 0.125
.\.venv\Scripts\python.exe touch_filter_plot.py "CS_100k-230MHz_3_filter.csv" --column "Touch ON/OFF Difference" --filter butter --cutoff 5 --fs 60 --order 3
```

The CLI default fs is 60 Hz and EMA alpha is 0.2 (GUI alpha is 0.1). It explicitly creates a floating-point EMA buffer with `np.zeros_like(x, dtype=float)`; unlike the GUI median it also increments an even window to the next odd number. Set --fs only after confirming actual cadence. Raw QE preambles still need cleaning. Commands plot but do not export filtered data. Keep moving-average windows no longer than the data, median windows odd and preferably no longer than the data, Butterworth cutoff strictly between zero and Nyquist, and sufficient samples for forward-backward padding (the independent SciPy 1.17.0 test rejected an eight-sample input for a third-order filtfilt with padlen=12); use SG window no longer than the data and polynomial order less than N (an odd window is easiest to reason about). Treat dependency errors as software setup/parameter problems, not microcontroller failures.

## Moving from an offline plot to real touch detection

1. **Agree on the data definition.** Preserve sample validity, scan cadence, independent press/release markers, raw counts, baseline and threshold. Do not silently fill a missing scan with zero. Distinguish each physical press opportunity from each recorded status row.
2. **Measure a baseline.** Collect no-touch, touch, short and long presses with and without interference, using the same electrode, cadence and settings.
3. **Compare events, not just variance.** Align raw and filtered samples and evaluate ON/OFF latency in samples, miss/false events and longest continuous withholding; state how thresholds change. Keep the denominator of each comparison consistent.
4. **Only put causal algorithms on the microcontroller.** Centered convolution/median and forward-backward filtfilt use future data. Define past-only windows, valid sample intervals, startup, arithmetic limits, fixed point, missed scans and recovery, and cross-check the embedded result sample-by-sample against a causal host reference with labelled data. A smooth count does not establish that the sensor's measurement fault disappeared.
5. **Revalidate the actual hardware.** The repo contains neither the target-board connections nor an injection setup, part revision or qualification report. It cannot specify MCU pins, a passed immunity class or production settings. Use the actual acquisition cadence, coupling path, threshold and agreed test plan of the target implementation.

## Three source details that matter when extending the app

- [WaveformAnalyzer](touch_filter_gui.py#L47-L111) calculates mean, standard deviation, range, kurtosis/skewness and a Welch PSD dominant frequency with an assumed fs=1000 Hz and nperseg=1024. Noise level is std/mean (or std for mean zero). Its heuristic uses noise >0.1 and frequency 10 Hz to recommend butter/median or ema/moving_avg. **It is not invoked in the current main GUI path**, and its assumed sampling rate differs from the default Butterworth 60 Hz. It is not a calibrated classification or measured SNR.
- [Code generation helpers](touch_filter_gui.py#L191-L288) create Python, C and Excel templates; the current UI is not seen to initialize code_language/filter_code_text and invoke [update_filter_code](touch_filter_gui.py#L1167-L1184). This is not a fully wired portable-code export. C mean/median truncate windows at boundaries rather than using SciPy zero padding; for an even window the C loop visits N+1 points and can overflow the median window buffer. The Excel EMA template refers to B0, not a ready-to-fill worksheet formula. [CustomFilter](touch_filter_gui.py#L113-L139) uses eval and is not connected to the normal eight-filter menu. It is no safe expression sandbox; never run untrusted formulas.
- [Plotting](touch_filter_gui.py#L1728-L1881) puts every selected channel on the main axis; the second Y axis exists for compatibility. A status bit 0/1 will be invisible next to 46k counts, so inspect delta and status separately or redraw a separate subplot. [Range optimization](touch_filter_gui.py#L1991-L2043) uses 5th and 95th percentiles plus half that interval on either side, potentially hiding extreme spikes; it references uninitialized x_min/x_max/y_min/y_max widgets. The manual-range and reset paths have similar missing controls. These are static source observations, not claims of GUI interaction coverage.

## Evidence and scope

This tutorial is based on original source revision `5ad61ac2f514f5b8ff4baf0dec4ec5005d946fff`. All five public CSVs were independently read and compared against their Git blob hashes, every common field and archived processing column was checked numerically; XLSX internal XML was inspected. A synthetic experiment executed the extracted TouchFilter class (Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0), including an even median window, overlong mean window, Butterworth critical frequency and short-input error, integer EMA behavior and the threshold/rate/group counterexamples. These are offline data and code checks. The PyQt desktop interface was not run; no board firmware was programmed and no EMC retest was performed. Original Python files, measurement data and spreadsheet are unchanged. There is no standalone LICENSE file in the source revision, so no new license claim is made here.

If there is one takeaway, it is this: **find the actual timing of valid presses and the delay of the filter before trying to optimize the appearance of the curve.**