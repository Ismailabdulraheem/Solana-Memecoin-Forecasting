WITH token_list AS (
    SELECT '{token}' AS token_mint
),
classified_trades AS (
    SELECT 
        block_time,
        trader_id,
        amount_usd,
        CASE 
            WHEN token_bought_mint_address = token_mint THEN token_mint
            WHEN token_sold_mint_address = token_mint THEN token_mint
        END AS token_mint,
        CASE 
            WHEN token_bought_mint_address = token_mint THEN 'buy'
            WHEN token_sold_mint_address = token_mint THEN 'sell'
        END AS side
    FROM dex_solana.trades, token_list
    WHERE (token_bought_mint_address = token_mint OR token_sold_mint_address = token_mint)
      {time_filter}
)
SELECT 
    FROM_UNIXTIME(FLOOR(TO_UNIXTIME(block_time) / 300) * 300) AS timestamp,
    token_mint AS token_address,
    COUNT(DISTINCT CASE WHEN side = 'buy'  THEN trader_id END) AS unique_buyers,
    COUNT(DISTINCT CASE WHEN side = 'sell' THEN trader_id END) AS unique_sellers,
    SUM(CASE WHEN side = 'buy'  THEN amount_usd ELSE 0 END)    AS buy_volume_usd,
    SUM(CASE WHEN side = 'sell' THEN amount_usd ELSE 0 END)    AS sell_volume_usd,
    (SUM(CASE WHEN side = 'buy' THEN amount_usd ELSE 0 END) 
     / NULLIF(SUM(CASE WHEN side = 'sell' THEN amount_usd ELSE 0 END), 0)) AS buy_sell_volume_ratio,
    COUNT(*) AS total_trades,
    SUM(CASE WHEN amount_usd > 5000 THEN 1 ELSE 0 END) AS large_trade_count
FROM classified_trades
WHERE token_mint IS NOT NULL
GROUP BY 1, 2
ORDER BY timestamp DESC