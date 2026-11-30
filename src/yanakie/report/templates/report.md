# The ground beneath the gateway to Wilsons Promontory

*Yanakie Isthmus ground-motion study — report skeleton. Numbers are filled only from registered, sourced values; results not yet processed render as PENDING.*

## 1. Hero

![F1](figures/F1_hero.png)

Fifteen years ago a satellite saw the ground at Yanakie sinking faster than almost anywhere in Gippsland. The researchers deferred it as a puzzle and **[HOLD: "nobody looked again" is unverified until the owner's deep literature sweep closes (DESIGN-A §8.4)]** We looked.

## 2. The unsolved observation

Ng, Ge & Li (2015) analysed ALOS PALSAR data ({{lit:ng2015.alos_epoch}}, ascending, L-band) and reported, at the Yanakie–Wilsons Promontory junction, local subsidence zones exceeding {{lit:ng2015.yanakie_subsidence_los}} (line of sight), nonlinear in time, and uplift of up to {{lit:ng2015.prom_uplift}} on the Promontory. They deferred both: "more data required".

![F2](figures/F2_baseline.png)

## 3. What we did differently

Free Sentinel-1 data, two viewing geometries where the original study had one, processed on Copernicus cloud infrastructure, tied to a reference frame only where the evidence supports it, with a full uncertainty budget. Ng et al. used an ascending geometry; our primary stack is descending, so the sign of line-of-sight motion differs for the same east–west movement.

![F3](figures/F3_geometry.png)

Acquisition coverage, from our own catalogue:

The archive is best described as two depth-snapshots bridged by a decade-spanning, but gappy, line-of-sight record.

![Coverage](figures/F_coverage.png)

![Acquisition calendar](figures/F_calendar.png)

## 4. What we found

Persistence of the Yanakie feature (descending LOS rate, window `desc_decade`): {{result:desc_decade.yanakie_rate}}.

2D snapshot 2019–2021 (east / up): {{result:dual_2019_2021.east_rate}} / {{result:dual_2019_2021.up_rate}}.

2D snapshot 2025 onwards (east / up): {{result:dual_2025_present.east_rate}} / {{result:dual_2025_present.up_rate}}.

Stable-background scatter: {{result:desc_decade.stable_scatter}}.

![F4](figures/F4_desc_map.png) ![F5](figures/F5_2d_maps.png) ![F6](figures/F6_budget.png) ![F7](figures/F7_timeseries.png)

## 5. Why it matters

Coastal ground motion compounds relative sea-level exposure; this is a national-park gateway community; unanswered satellite observations deserve revisiting. The coastal record is contested in the literature: Ng et al. described the coast as {{lit:ng2015.coast_status}}, while Johnston et al. (2021) measured coastal vertical land motion of about {{lit:johnston2021.coastal_vlm_mean}} (2015–2018, further east). Our results inform, but do not adjudicate, that conflict.

![F8](figures/F8_coastal_context.png)

## 6. The honest bits

{{table:T1}}

Acquisition gap structure (computed from our catalogue):

{{table:T1_gaps}}
