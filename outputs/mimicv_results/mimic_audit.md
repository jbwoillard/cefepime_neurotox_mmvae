# MIMIC-IV Audit

Generated: 2026-02-26T14:32:37.097751

Data directory: `data_mimicv`

## Summary

| Table | Rows | Cols | Size (MB) |
|-------|------|------|----------|
| admissions | 546,028 | 16 | 19.0 |
| d_hcpcs | 89,208 | 4 | 0.4 |
| d_icd_diagnoses | 112,107 | 3 | 0.8 |
| d_icd_procedures | 86,423 | 3 | 0.6 |
| d_labitems | 1,650 | 4 | 0.0 |
| diagnoses_icd | 6,364,488 | 5 | 32.0 |
| drgcodes | 761,856 | 7 | 9.3 |
| emar | 42,808,593 | 12 | 773.7 |
| emar_detail | 87,371,064 | 33 | 713.5 |
| hcpcsevents | 186,074 | 6 | 2.1 |
| labevents | 158,374,764 | 16 | 2472.8 |
| microbiologyevents | 3,988,224 | 25 | 112.2 |
| omr | 7,753,027 | 5 | 42.0 |
| patients | 364,627 | 6 | 2.7 |
| pharmacy | 17,847,567 | 27 | 501.4 |
| poe | 52,212,109 | 12 | 635.7 |
| poe_detail | 8,504,982 | 5 | 52.7 |
| prescriptions | 20,292,611 | 21 | 578.2 |
| procedures_icd | 859,655 | 6 | 7.4 |
| provider | 42,244 | 1 | 0.1 |
| services | 593,071 | 5 | 8.2 |
| transfers | 2,413,581 | 7 | 44.0 |

## Cefepime Detection

- **emar.csv.gz** (col: `medication`): 208900 records
- **prescriptions.csv.gz** (col: `drug`): 74129 records
- **pharmacy.csv.gz** (col: `medication`): 73971 records
- **poe.csv.gz** (col: `order_type`): 0 records

## Table Details

### admissions
- Path: `data_mimicv/admissions.csv.gz`
- Rows: 546,028
- Size: 19.0 MB
- Columns (16):
  - `subject_id`
  - `hadm_id`
  - `admittime`
  - `dischtime`
  - `deathtime`
  - `admission_type`
  - `admit_provider_id`
  - `admission_location`
  - `discharge_location`
  - `insurance`
  - `language`
  - `marital_status`
  - `race`
  - `edregtime`
  - `edouttime`
  - `hospital_expire_flag`

### d_hcpcs
- Path: `data_mimicv/d_hcpcs.csv.gz`
- Rows: 89,208
- Size: 0.4 MB
- Columns (4):
  - `code`
  - `category`
  - `long_description`
  - `short_description`

### d_icd_diagnoses
- Path: `data_mimicv/d_icd_diagnoses.csv.gz`
- Rows: 112,107
- Size: 0.8 MB
- Columns (3):
  - `icd_code`
  - `icd_version`
  - `long_title`

### d_icd_procedures
- Path: `data_mimicv/d_icd_procedures.csv.gz`
- Rows: 86,423
- Size: 0.6 MB
- Columns (3):
  - `icd_code`
  - `icd_version`
  - `long_title`

### d_labitems
- Path: `data_mimicv/d_labitems.csv.gz`
- Rows: 1,650
- Size: 0.0 MB
- Columns (4):
  - `itemid`
  - `label`
  - `fluid`
  - `category`

### diagnoses_icd
- Path: `data_mimicv/diagnoses_icd.csv.gz`
- Rows: 6,364,488
- Size: 32.0 MB
- Columns (5):
  - `subject_id`
  - `hadm_id`
  - `seq_num`
  - `icd_code`
  - `icd_version`

### drgcodes
- Path: `data_mimicv/drgcodes.csv.gz`
- Rows: 761,856
- Size: 9.3 MB
- Columns (7):
  - `subject_id`
  - `hadm_id`
  - `drg_type`
  - `drg_code`
  - `description`
  - `drg_severity`
  - `drg_mortality`

### emar
- Path: `data_mimicv/emar.csv.gz`
- Rows: 42,808,593
- Size: 773.7 MB
- Columns (12):
  - `subject_id`
  - `hadm_id`
  - `emar_id`
  - `emar_seq`
  - `poe_id`
  - `pharmacy_id`
  - `enter_provider_id`
  - `charttime`
  - `medication`
  - `event_txt`
  - `scheduletime`
  - `storetime`

### emar_detail
- Path: `data_mimicv/emar_detail.csv.gz`
- Rows: 87,371,064
- Size: 713.5 MB
- Columns (33):
  - `subject_id`
  - `emar_id`
  - `emar_seq`
  - `parent_field_ordinal`
  - `administration_type`
  - `pharmacy_id`
  - `barcode_type`
  - `reason_for_no_barcode`
  - `complete_dose_not_given`
  - `dose_due`
  - `dose_due_unit`
  - `dose_given`
  - `dose_given_unit`
  - `will_remainder_of_dose_be_given`
  - `product_amount_given`
  - `product_unit`
  - `product_code`
  - `product_description`
  - `product_description_other`
  - `prior_infusion_rate`
  - `infusion_rate`
  - `infusion_rate_adjustment`
  - `infusion_rate_adjustment_amount`
  - `infusion_rate_unit`
  - `route`
  - `infusion_complete`
  - `completion_interval`
  - `new_iv_bag_hung`
  - `continued_infusion_in_other_location`
  - `restart_interval`
  - `side`
  - `site`
  - `non_formulary_visual_verification`

### hcpcsevents
- Path: `data_mimicv/hcpcsevents.csv.gz`
- Rows: 186,074
- Size: 2.1 MB
- Columns (6):
  - `subject_id`
  - `hadm_id`
  - `chartdate`
  - `hcpcs_cd`
  - `seq_num`
  - `short_description`

### labevents
- Path: `data_mimicv/labevents.csv.gz`
- Rows: 158,374,764
- Size: 2472.8 MB
- Columns (16):
  - `labevent_id`
  - `subject_id`
  - `hadm_id`
  - `specimen_id`
  - `itemid`
  - `order_provider_id`
  - `charttime`
  - `storetime`
  - `value`
  - `valuenum`
  - `valueuom`
  - `ref_range_lower`
  - `ref_range_upper`
  - `flag`
  - `priority`
  - `comments`

### microbiologyevents
- Path: `data_mimicv/microbiologyevents.csv.gz`
- Rows: 3,988,224
- Size: 112.2 MB
- Columns (25):
  - `microevent_id`
  - `subject_id`
  - `hadm_id`
  - `micro_specimen_id`
  - `order_provider_id`
  - `chartdate`
  - `charttime`
  - `spec_itemid`
  - `spec_type_desc`
  - `test_seq`
  - `storedate`
  - `storetime`
  - `test_itemid`
  - `test_name`
  - `org_itemid`
  - `org_name`
  - `isolate_num`
  - `quantity`
  - `ab_itemid`
  - `ab_name`
  - `dilution_text`
  - `dilution_comparison`
  - `dilution_value`
  - `interpretation`
  - `comments`

### omr
- Path: `data_mimicv/omr.csv.gz`
- Rows: 7,753,027
- Size: 42.0 MB
- Columns (5):
  - `subject_id`
  - `chartdate`
  - `seq_num`
  - `result_name`
  - `result_value`

### patients
- Path: `data_mimicv/patients.csv.gz`
- Rows: 364,627
- Size: 2.7 MB
- Columns (6):
  - `subject_id`
  - `gender`
  - `anchor_age`
  - `anchor_year`
  - `anchor_year_group`
  - `dod`

### pharmacy
- Path: `data_mimicv/pharmacy.csv.gz`
- Rows: 17,847,567
- Size: 501.4 MB
- Columns (27):
  - `subject_id`
  - `hadm_id`
  - `pharmacy_id`
  - `poe_id`
  - `starttime`
  - `stoptime`
  - `medication`
  - `proc_type`
  - `status`
  - `entertime`
  - `verifiedtime`
  - `route`
  - `frequency`
  - `disp_sched`
  - `infusion_type`
  - `sliding_scale`
  - `lockout_interval`
  - `basal_rate`
  - `one_hr_max`
  - `doses_per_24_hrs`
  - `duration`
  - `duration_interval`
  - `expiration_value`
  - `expiration_unit`
  - `expirationdate`
  - `dispensation`
  - `fill_quantity`

### poe
- Path: `data_mimicv/poe.csv.gz`
- Rows: 52,212,109
- Size: 635.7 MB
- Columns (12):
  - `poe_id`
  - `poe_seq`
  - `subject_id`
  - `hadm_id`
  - `ordertime`
  - `order_type`
  - `order_subtype`
  - `transaction_type`
  - `discontinue_of_poe_id`
  - `discontinued_by_poe_id`
  - `order_provider_id`
  - `order_status`

### poe_detail
- Path: `data_mimicv/poe_detail.csv.gz`
- Rows: 8,504,982
- Size: 52.7 MB
- Columns (5):
  - `poe_id`
  - `poe_seq`
  - `subject_id`
  - `field_name`
  - `field_value`

### prescriptions
- Path: `data_mimicv/prescriptions.csv.gz`
- Rows: 20,292,611
- Size: 578.2 MB
- Columns (21):
  - `subject_id`
  - `hadm_id`
  - `pharmacy_id`
  - `poe_id`
  - `poe_seq`
  - `order_provider_id`
  - `starttime`
  - `stoptime`
  - `drug_type`
  - `drug`
  - `formulary_drug_cd`
  - `gsn`
  - `ndc`
  - `prod_strength`
  - `form_rx`
  - `dose_val_rx`
  - `dose_unit_rx`
  - `form_val_disp`
  - `form_unit_disp`
  - `doses_per_24_hrs`
  - `route`

### procedures_icd
- Path: `data_mimicv/procedures_icd.csv.gz`
- Rows: 859,655
- Size: 7.4 MB
- Columns (6):
  - `subject_id`
  - `hadm_id`
  - `seq_num`
  - `chartdate`
  - `icd_code`
  - `icd_version`

### provider
- Path: `data_mimicv/provider.csv.gz`
- Rows: 42,244
- Size: 0.1 MB
- Columns (1):
  - `provider_id`

### services
- Path: `data_mimicv/services.csv.gz`
- Rows: 593,071
- Size: 8.2 MB
- Columns (5):
  - `subject_id`
  - `hadm_id`
  - `transfertime`
  - `prev_service`
  - `curr_service`

### transfers
- Path: `data_mimicv/transfers.csv.gz`
- Rows: 2,413,581
- Size: 44.0 MB
- Columns (7):
  - `subject_id`
  - `hadm_id`
  - `transfer_id`
  - `eventtype`
  - `careunit`
  - `intime`
  - `outtime`

