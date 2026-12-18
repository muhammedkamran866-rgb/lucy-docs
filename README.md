# Discretionary Accruals and Firm Characteristics: Replication Package

**Paper:** What Firms' Books Reveal: Discretionary Accruals, Firm Characteristics and the Structure of Earnings Management in US Listed Companies, 2016–2025  
**Authors:** Muhammad Kamran, , Zihan Gao  
**Affiliation:** Shijiazhuang Tiedao University, China

## Overview
This repository contains the Python scripts, industry mapping (`sic_map.parquet`), descriptive statistics, and regression outputs used to reconstruct the modified Jones model from SEC XBRL filings and generate the results reported in the paper.

## Data Source
Raw financial statement data are obtained from the U.S. Securities and Exchange Commission (SEC) public XBRL company-facts interface and are freely available. Summary outputs and audit files are included here for reproducibility.

## Scripts (Execution Order)
- `step1_check.py` – Initial validation
- `step2_parse.py` – Parse raw XBRL filings
- `step3_pivot.py` – Pivot financial statement items
- `step4_jones.py` – Estimate modified Jones model
- `step5_check.py` – Diagnostics
- `step6_analysis.py` – Main panel regressions
- `step7_clean_summary.py` – Sample attrition summary
- `step8_final_tables.py` – Generate final tables
- `step9_paper_tables.py` – Format manuscript tables
- `step10_final_roa.py` – Profitability subsample analysis
- `step11_paper_outputs.py` – Final paper outputs
- `singlemergefile.py` – Merge utility

## Output Files
- `descriptive_stats.csv`, `descriptive_stats_final.csv`, `descriptive_stats_paper.csv`
- `regression_FINAL.csv`, `regression_paper_table.csv`, `regression_summary.txt`

## Citation
Kamran, M., Geng, L., & Gao, Z. (2026). What Firms' Books Reveal: Discretionary Accruals, Firm Characteristics and the Structure of Earnings Management in US Listed Companies, 2016–2025.
