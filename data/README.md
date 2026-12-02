# Input data

The input data are public under CC BY 4.0 but are not redistributed here. Download them from the sources below and place them in this folder as follows (file names are case-sensitive):

```
data/
├── boundary_actual.csv              ┐
├── boundary_forecast_d1.csv         │
├── calendar.csv                     │  GD-Spot v1.1
├── legacy_settlement.csv            │
├── nodal_price.csv                  │
├── weather_21city_d1_forecast.csv   │
├── west_to_east_channels.csv        ┘
├── eweld_hourly.npz                    EWELD, prepared with code/prep_eweld.py
└── dataset0/Dataset/                   Guangdong Smart Grid AI dataset (IEEE DataPort)
    ├── Guangdong electricity market data/
    │   ├── Guangdong_Electricity_Spot_Day-ahead_Prices_2024-2025.csv
    │   └── Guangdong_Electricity_Spot_Real-time_Prices_2024-2025.csv
    └── Industry and Commerce_Load_Data_CSV/
        └── *.csv  (enterprise load files)
```

Then run `python tools/verify_data.py`; it compares every file with `SHA256SUMS.txt`.

## 1. GD-Spot v1.1

Liu, H. et al. A multi-source benchmark dataset for day-ahead electricity-price forecasting in the Guangdong spot market (version 1.1). Zenodo (2026). https://doi.org/10.5281/zenodo.23856339

Copy the following tables of the record to `data/` without changes:

| Record path | Used for |
|---|---|
| `data/market/legacy_settlement.csv` | Day-ahead and real-time uniform settlement-point prices (2025–2026) |
| `data/market/boundary_forecast_d1.csv` | Day-ahead boundary forecasts (features; system load forecast for synthetic load) |
| `data/market/boundary_actual.csv` | Actual system load (synthetic load) |
| `data/market/west_to_east_channels.csv` | West-to-East forecasts (features) |
| `data/market/nodal_price.csv` | Day-ahead nodal price (lagged features) |
| `data/weather/weather_21city_d1_forecast.csv` | 21-city ICON Global forecasts (features) |
| `data/external/calendar.csv` | Holiday calendar 2025–2026 |

## 2. EWELD

Electricity consumption of industrial and commercial users of a South China retailer, 15-minute resolution. See the data record cited in https://doi.org/10.1038/s41597-023-02503-6.

Download the archive `EWELD.zip` and run

```bash
python code/prep_eweld.py path/to/EWELD.zip
```

which writes `data/eweld_hourly.npz` (hourly means, October 2019 to August 2022) and prints the number of users with at least 95% coverage for the 208- and 260-week shifts.

## 3. Guangdong Smart Grid AI dataset

IEEE DataPort, https://doi.org/10.21227/9avf-qp24. Unpack the downloaded archive (`Dataset_0.7z`) so that its `Dataset/` folder becomes `data/dataset0/Dataset/`. Exp. 3 uses the enterprise loads and the 2024 day-ahead and real-time prices; Exp. 7 uses the 2024 prices to extend the GD-Spot spreads backwards.

## Checksums

`SHA256SUMS.txt` lists the SHA-256 of every input file as used for the article, and, for reference, of the archives as downloaded.
