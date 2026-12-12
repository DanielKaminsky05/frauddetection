-- Final training table: one row per transaction with features, label and a
-- time-based split. Splitting by day (not at random) means the model is always
-- evaluated on a period it has never seen, as it would be in production.

with txn as (
    select * from {{ ref('stg_transactions') }}
),

card_daily as (
    select
        card_id,
        transaction_day,
        active_days_before,
        prev_active_day_amount,
        days_since_prev_active_day,
        avg_daily_amount_before
    from {{ ref('int_card_daily') }}
),

bounds as (
    select min(transaction_day) as first_day, max(transaction_day) - min(transaction_day) + 1 as n_days
    from txn
)

select
    txn.*,
    card_daily.active_days_before          as card_active_days_before,
    card_daily.prev_active_day_amount      as card_prev_active_day_amount,
    card_daily.days_since_prev_active_day  as card_days_since_prev_active_day,
    card_daily.avg_daily_amount_before     as card_avg_daily_amount_before,
    case
        when txn.transaction_day - bounds.first_day < floor(bounds.n_days * {{ var('train_frac') }})
            then 'train'
        when txn.transaction_day - bounds.first_day < floor(bounds.n_days * ({{ var('train_frac') }} + {{ var('valid_frac') }}))
            then 'valid'
        else 'test'
    end as split
from txn
left join card_daily using (card_id, transaction_day)
cross join bounds
