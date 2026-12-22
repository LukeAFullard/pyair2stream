# Swiss river data

Daily air temperature, water temperature and discharge for three Swiss rivers, used by
the [examples](../../examples/README.md) and the [validation
suite](../../validation/README.md).

| File prefix | River, gauge | Regime | Calibration period | Validation period |
|---|---|---|---|---|
| `MAH_2369` | Mentue, Yvonand (La Mauguettaz) | natural, lowland | 2002–2009 | 2010–2012 |
| `SIO_2011` | Rhône, Sion | regulated (hydropower) | 1984–2004 | 2005–2013 |
| `DAV_2327` | Dischmabach, Davos (Kriegsmatte) | snow-fed | 2003–2009 | 2010–2012 |

`MAH` and `DAV` are the MeteoSwiss air-temperature stations; `2369`, `2011` and `2327`
are the FOEN river gauges.

## Files

| File | What it is |
|---|---|
| `<station>_calibration.csv`, `<station>_validation.csv` | **the data to use**, in pyair2stream's format (`Date, T_air, T_water, Discharge`; empty = missing) |
| `original/` | the same data exactly as distributed with the original air2stream code (`_cc` = calibration, `_cv` = validation; `-999` = missing) |
| `convert.py` | makes the first from the second; the values are unchanged |
| `published/` | published parameters and errors, reproduced by the validation suite (below) |

**Units.** Air and water temperature are daily means in °C. Discharge is a daily mean.
The files do not state its unit, but its size (a calibration mean of about 1.5 for the
Mentue and Dischmabach, and 106 for the Rhône) fits FOEN's usual m³/s. The unit does not
affect results, because only the ratio to the mean discharge enters the model.

**Gaps.** Air temperature and discharge are complete. Water temperature has a few gaps
(Dischmabach: 2,197 of 2,557 calibration days measured).

**Published results** in `published/`:

- the supplementary spreadsheets of Piccolroaz et al. (2016), with the parameters of
  every version (`Parameter_values`) and the calibration and validation RMSE (`AIC`),
  used by V2;
- `Toffolon_Piccolroaz_ERL2015.csv`, with the parameters (Table 1 of the supplementary
  information) and the RMSE and NSE (Table 2) of Toffolon and Piccolroaz (2015) for the
  same rivers, used by V13. It was transcribed by a script from the PDFs distributed
  with the original code (`References/Main/`), and checked against a second, manual
  transcription. Blank: the version does not use that parameter. The paper prints other
  periods for the Rhône than its results correspond to
  ([details](../../docs/PUBLISHED_RESULTS.md#1-toffolon-and-piccolroaz-2015)).

## Source and licence

Measured by the Swiss Federal Office for the Environment (FOEN; water temperature and
discharge) and the Swiss Meteorological Institute (MeteoSwiss; air temperature), as
described in Piccolroaz et al. (2016). Distributed with the air2stream code by its
authors under the Creative Commons Attribution-ShareAlike 3.0 licence:
https://github.com/spiccolroaz/air2stream (commit `d4834bc`, folders `Switzerland/` and
`References/Main/`). The files here are byte-identical to those (SHA-256, first 16
characters):

| File | SHA-256 |
|---|---|
| `original/MAH_2369_cc.txt` | `038943e8c16a5c8a` |
| `original/MAH_2369_cv.txt` | `f31d4b360693494f` |
| `original/SIO_2011_cc.txt` | `7c744894234b0933` |
| `original/SIO_2011_cv.txt` | `c65c83f2ced6c499` |
| `original/DAV_2327_cc.txt` | `96aced529be5bdb3` |
| `original/DAV_2327_cv.txt` | `c8485235c40b2ec7` |

The 2015 values are from:

> Toffolon, M. and Piccolroaz, S. (2015). A hybrid model for river water temperature as
> a function of air temperature and discharge. *Environmental Research Letters*, 10,
> 114011. https://doi.org/10.1088/1748-9326/10/11/114011

If you use these data, cite:

> Piccolroaz, S., Calamita, E., Majone, B., Gallice, A., Siviglia, A. and Toffolon, M.
> (2016). Prediction of river water temperature: a comparison between a new family of
> hybrid models and statistical approaches. *Hydrological Processes*, 30, 3901–3917.
> https://doi.org/10.1002/hyp.10913
