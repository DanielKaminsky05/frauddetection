-- Clean types and rename IEEE-CIS columns to snake_case. One row per transaction.
-- TransactionDT is seconds from an undisclosed reference; 2017-12-01 is the
-- commonly assumed start date and is used only to give a readable timestamp.

with source as (
    select * from {{ source('spark', 'features') }}
)

select
    -- keys and label
    cast(TransactionID as bigint)                          as transaction_id,
    cast(isFraud as integer)                               as is_fraud,
    card_id,

    -- time
    cast(TransactionDT as bigint)                          as transaction_dt,
    cast(transaction_day as integer)                       as transaction_day,
    timestamp '2017-12-01' + to_seconds(TransactionDT)     as transaction_ts,
    hour_of_day,
    day_of_week,

    -- amount
    cast(TransactionAmt as double)                         as amount,
    log_amt,
    amt_cents,

    -- raw card / address / email / device fields
    ProductCD                                              as product_cd,
    cast(card1 as integer)                                 as card1,
    cast(card2 as double)                                  as card2,
    cast(card3 as double)                                  as card3,
    card4                                                  as card_network,
    cast(card5 as double)                                  as card5,
    card6                                                  as card_type,
    cast(addr1 as double)                                  as addr1,
    cast(addr2 as double)                                  as addr2,
    cast(dist1 as double)                                  as dist1,
    lower(P_emaildomain)                                   as p_emaildomain,
    lower(R_emaildomain)                                   as r_emaildomain,
    DeviceType                                             as device_type,
    DeviceInfo                                             as device_info,
    cast(has_identity as integer)                          as has_identity,

    -- anonymised count (C), timedelta (D) and match (M) features
    {% for i in range(1, 15) %}cast(C{{ i }} as double) as c{{ i }},
    {% endfor %}
    {% for i in range(1, 16) %}cast(D{{ i }} as double) as d{{ i }},
    {% endfor %}
    -- M1-M3, M5-M9 are T/F flags; M4 is categorical (M0/M1/M2)
    {% for i in range(1, 10) if i != 4 %}case M{{ i }} when 'T' then 1 when 'F' then 0 end as m{{ i }},
    {% endfor %}
    M4                                                     as m4,

    -- engineered in Spark (point-in-time)
    card_txn_count_1h,
    card_amt_sum_1h,
    card_txn_count_24h,
    card_amt_sum_24h,
    card_txn_count_7d,
    card_amt_sum_7d,
    device_txn_count_24h,
    card_txn_count_prior,
    card_amt_mean_prior,
    card_amt_std_prior,
    card_amt_max_prior,
    amt_zscore_card,
    amt_to_card_mean,
    amt_above_card_max,
    secs_since_last_card_txn,
    is_new_device_for_card,
    is_new_p_email_for_card,
    is_new_r_email_for_card,
    is_new_addr_for_card1,
    card_n_devices_so_far,
    card_n_p_emails_so_far,
    freq_card1,
    freq_card_id,
    freq_addr1,
    freq_p_emaildomain,
    freq_r_emaildomain,
    freq_deviceinfo,

    -- IEEE-CIS 1st-place style features, made point-in-time (spark/features.py)
    {% for n in [1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 15] %}d{{ n }}_norm,
    {% endfor %}
    {% for i in range(1, 15) %}uid_c{{ i }}_mean,
    {% endfor %}
    {% for i in [1, 2, 3, 5, 6, 7, 8, 9] %}uid_m{{ i }}_mean,
    {% endfor %}
    uid_dist1_mean,
    uid_d4_norm_mean,
    uid_d10_norm_mean,
    uid_d15_norm_mean,
    uid_d15_norm_std,

    -- entity-graph features
    fp_n_cards_so_far,
    fp_txn_count_7d,
    fp_new_cards_7d,
    card1_n_cards_so_far,
    card_max_fp_cards_so_far,

    -- numeric identity fields and Vesta's masked V features
    {% for i in range(1, 12) %}cast(id_{{ '%02d' % i }} as double) as id_{{ '%02d' % i }},
    {% endfor %}
    {% for i in range(1, 340) %}cast(V{{ i }} as double) as v{{ i }}{{ "," if not loop.last }}
    {% endfor %}

from source
