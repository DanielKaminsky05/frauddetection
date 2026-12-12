-- Fails if any test-period transaction happens before the last training transaction,
-- i.e. if the split would let the model train on the future.
with bounds as (
    select
        max(case when split = 'train' then transaction_dt end) as last_train_dt,
        min(case when split = 'test'  then transaction_dt end) as first_test_dt
    from {{ ref('fct_model_input') }}
)
select * from bounds where first_test_dt <= last_train_dt
