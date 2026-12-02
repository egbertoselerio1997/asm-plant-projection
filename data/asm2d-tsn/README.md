# ASM2d with two-step nitrification

`asm2d_tsn_workbook.xlsx` supplies the twenty-component order, cached Petersen
stoichiometric matrix, reporting/composition weights and biological parameters.
The reader consumes cached XLSX values, never executes Excel formulas, and
audits missing values, dimensions, rank and continuity before generation.

`config/plant.json` records aliases and three declared missing kinetic supplements
as well as the exact metal-phosphate phosphorus coefficient `1/4.87`, replacing
the workbook's rounded `0.205` for continuity. The workbook is not modified.
Both the original workbook hash and the corrected numerical contract accompany
every generated dataset. See the article supplementary material for the complete
scientific parameterization.
