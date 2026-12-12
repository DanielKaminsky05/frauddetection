-- Daily spend and fraud counts per card, plus point-in-time history of prior days.
-- Fraud counts are for monitoring only; they are NOT used as model features, since
-- chargeback labels arrive weeks late in reality.

with daily as (
    select
        card_id,
        transaction_day,
        count(*)                                   as n_txn,
        sum(amount)                                as total_amount,
        max(amount)                                as max_amount,
        sum(is_fraud)                              as n_fraud,
        sum(case when is_fraud = 1 then amount else 0 end) as fraud_amount
    from {{ ref('stg_transactions') }}
    group by 1, 2
)

select
    *,
    -- history strictly before this day
    row_number() over w - 1                        as active_days_before,
    lag(total_amount) over w                       as prev_active_day_amount,
    transaction_day - lag(transaction_day) over w  as days_since_prev_active_day,
    avg(total_amount) over (
        partition by card_id order by transaction_day
        rows between unbounded preceding and 1 preceding
    )                                              as avg_daily_amount_before
from daily
window w as (partition by card_id order by transaction_day)
