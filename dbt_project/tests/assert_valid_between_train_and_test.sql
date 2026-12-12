-- Validation must sit strictly between train and test in time (it's used for tuning and
-- calibration, so it has to look like "the next period" to the model).
with bounds as (
    select
        max(case when split = 'train' then transaction_dt end) as last_train_dt,
        min(case when split = 'valid' then transaction_dt end) as first_valid_dt,
        max(case when split = 'valid' then transaction_dt end) as last_valid_dt,
        min(case when split = 'test'  then transaction_dt end) as first_test_dt
    from {{ ref('fct_model_input') }}
)
select * from bounds
where first_valid_dt <= last_train_dt or first_test_dt <= last_valid_dt
