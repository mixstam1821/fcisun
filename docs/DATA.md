# The data

| | input: FCI Level-1c | truth: solar flux |
|---|---|---|
| what | satellite radiances, every 10 min | radiation at the ground (`DSSF_TOT`, W/m²) |
| source | EUMETSAT Data Store `EO:EUM:DAT:0662` | [LSA SAF data service](https://datalsasaf.lsasvcs.ipma.pt/PRODUCTS/) |
| account | EUMETSAT key and secret | LSA SAF user and password |
| tool | fcicube | `fcisun fetch-truth` |

## Two truth products

| | `product = "msg"` | `product = "mtg"` |
|---|---|---|
| name | MDSSFTD (LSA-207) | MTDSSFTD |
| made from | SEVIRI, the older satellite | FCI itself |
| step | 15 min | 10 min |
| grid | 0.05° in the NetCDF files | not checked yet |
| period | 2004 to now | **starts on 2026-12-16** |
| use it for | training and testing | live verification; training in some months |

**Train on `msg`.** It covers all FCI days. It is also a fairer truth, because it comes from another instrument.

**About `mtg`:** it is new. On 26 December 2026 the server had no days before 16 December, and I found no public document. The file names and
the 10-minute step were read from the server. The inside of a file was **not** checked. Before you use it, download one file and run
`fcisun inspect-truth FILE`. fcisun expects `DSSF_TOT` on 1-D `lat` and `lon`, as in the MSG files, and stops with a clear message if it is different.

**Sea and very thick clouds:** the real files have no values over the sea, so the model learns only from land. The map still shows values over the
sea, but nobody has checked them. Under very thick clouds the product can be exactly 0. fcisun keeps these zeros as "very dark" where the cell has
positive values at other times, and treats cells that are always 0 as unknown.

## Clear-sky index

The model predicts `kc = radiation / clear-sky radiation`: 1 means no cloud, 0.3 a thick cloud. Values a little above 1 are possible. The
clear-sky radiation is the Ineichen-Perez model with the turbidity and altitude maps of pvlib. On a dusty day the real clear sky is darker than this
model, so kc stays below 1 without any cloud. The network can learn part of this, because dust shows in `ir_87`, `ir_105` and `ir_123`.

## Time

- FCI scans from south to north in 10 minutes. Greece is seen about 8 minutes after the start, Germany about 9. A forecast time **T is the end of the scan**.
- A SEVIRI file with the time 10:00 shows Greece at about 10:10. fcisun computes this from the geometry. `fcisun check` tests it.
- The truth at T + 60 min is interpolated between the two nearest files.

## Which days

A good plan for one year of data:

| split | days | how |
|---|---|---|
| train | 25-60 | all seasons, mostly broken clouds |
| val | 8-12 | from the same seasons, one empty day on each side |
| test | 8-15 | a separate period; best is another year |

The period in `examples/greece.toml` follows the split of fcibolt, so an existing cube fits. Few days with different weather are worth more
than many scans of the same day.

## Storage

| | about |
|---|---|
| truth download | 4-5 MB per midday MSG file, about 55 files per summer day; only your area is kept (a few MB per day) |
| `truth_msg.zarr` | a few MB per day |
| patches | about 1 MB each |
| FCI | measure one day with `fcicube info`; daytime only saves a third to a half |

Acknowledge EUMETSAT and LSA SAF when you publish, and do not put raw data into the repository.
