# Data: ISS flow condensation database (498 tests)

Flow condensation of n-perfluorohexane (nPFH) in a 7.24 mm stainless-steel tube cooled by counterflowing water,
measured with the Flow Boiling and Condensation Experiment (FBCE) on the International Space Station (microgravity).
Data reduction as described in Section 2 of the paper and in the companion study (ref. [19] of the paper).

License: Creative Commons Attribution 4.0 International (CC BY 4.0).

## `ISS_microgravity_nodes.xlsx` (sheet `Nodes_ISS`): the nodes used by the PINNs

498 tests, 133,221 axial nodes (smooth-annular, wavy-annular and transition regimes; 0.02 ≤ x ≤ 0.99; first six nodes
after saturation removed; tests with a test-averaged heat transfer coefficient ≥ 0.25 kW m⁻² K⁻¹ and ≥ 7 nodes).

| Column | Unit | Description |
|---|---|---|
| `Case_ID` | – | Test identifier (`ISS_` + test number) |
| `test_number` | – | ISS test number |
| `node` | – | Node index along the tube |
| `z_m` | m | Axial position |
| `x_quality` | – | Local thermodynamic quality |
| `q_wall_W_m2` | W m⁻² | Local wall heat flux |
| `h_exp_W_m2K` | W m⁻² K⁻¹ | Measured local heat transfer coefficient |
| `mtotal_kg_s` | kg s⁻¹ | nPFH mass flow rate |
| `mg_kg_s`, `mf_kg_s` | kg s⁻¹ | Vapor and liquid mass flow rates, x ṁ and (1 − x) ṁ |
| `Gamma_fg_kg_s_m` | kg s⁻¹ m⁻¹ | Condensation rate per unit length, q″ π D / h_fg |
| `Xtt`, `We_star` | – | Lockhart–Martinelli parameter and modified Weber number |
| `regime` | – | Flow regime from the Kim and Mudawar map |

## `combined_all.xlsx` (sheet `Sheet1`): test-level measurements, read by the Newton–Raphson code

552 ISS tests (the Newton–Raphson notebook selects the 498 tests above). One row per test: operating conditions
(nPFH and water flow rates in g s⁻¹, module inlet pressure in psia, inlet temperature and quality), saturation
properties of nPFH, and the 300 s mean temperatures of the water (200° and 340°, 13 stations) and of the tube wall
(90°, 210° and 330°, 11 stations). Station positions are given in inches in the column names. Sheet `Info` describes
the columns.
