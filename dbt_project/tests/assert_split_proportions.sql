-- Sanity check on the split: train should hold most rows and every split must have fraud.
with s as (
    select split, count(*) as n, sum(is_fraud) as n_fraud
    from {{ ref('fct_model_input') }}
    group by split
)
select * from s
where n_fraud = 0
   or (split = 'train' and n < 0.5 * (select sum(n) from s))
