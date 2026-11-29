import pandas as pd
from pathlib import Path
import yaml

# this function generates a table with all ticker symbols and their first and last appearance in the QUANDL dataset
def get_quandl_catalog(
    quandl_csv_path: str,
    cache_path: str = "data/processed/quandl_catalog.parquet",
) -> pd.DataFrame:

    cache_file = Path(cache_path)
    if cache_file.exists():
        return pd.read_parquet(cache_file)

    stats = []
    # in chunks generate a dataframe with tickers and first and last appearance in that chunk
    for chunk in pd.read_csv(quandl_csv_path, usecols=["ticker", "date"], chunksize=1_000_000):
        grouped = chunk.groupby("ticker")["date"].agg(["min", "max"])
        stats.append(grouped)

    # fuse all chunk database together
    catalog = (
        pd.concat(stats)
        .groupby(level=0)
        .agg(min_date=("min", "min"), max_date=("max", "max"))
    )

    # make appearance dates sortable for pandas
    catalog["min_date"] = pd.to_datetime(catalog["min_date"])
    catalog["max_date"] = pd.to_datetime(catalog["max_date"])

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(cache_file)
    
    return catalog

def create_sp500_binary_matrix(
    csv_path: str,
    start_date: str = "1996-01-01",
    end_date: str = "2018-03-31",
) -> pd.DataFrame:

    # load csv out of fja05680 repository
    sp500_raw = pd.read_csv(csv_path)
    sp500_raw["date"] = pd.to_datetime(sp500_raw["date"])
    sp500_raw = sp500_raw.sort_values("date").set_index("date")

    # only look at the specific time period
    sp500_sub = sp500_raw.loc[start_date:end_date]

    # reduce data to only the last monthly available date
    monthly_lists = sp500_sub["tickers"].resample("ME").last().dropna()

    # new df where all tickers have single row with each monthly end date
    long_df = (
        monthly_lists.str.split(",")
        .explode()
        .str.strip()
        .reset_index()
        .rename(columns={"date": "Month_End", "tickers": "Ticker"})
    )

    long_df["Ticker"] = long_df["Ticker"].str.replace(".", "_", regex=False) # in the Quandl dataset tickers have "_" not "."
    long_df = long_df[long_df["Ticker"] != ""].drop_duplicates()
    long_df["In_Index"] = 1


    # as described in the paper we are making a pivot table with rows as the last available monthly date
    # and columns as all in the whole time period available tickers and values if the ticker was in the S&P500 at this moment
    binary_matrix = (
        long_df.pivot(index="Month_End", columns="Ticker", values="In_Index")
        .fillna(0)
        .astype("int8")
    )

    return binary_matrix


# This function was optimised by AI using caching and chunks
def load_quandl_prices(
    quandl_csv_path: str,
    valid_tickers: list[str],
    start_date: str = "1996-01-01",
    end_date: str = "2018-03-31",
    cache_path: str = "data/processed/sp500_adj_close.parquet",
) -> pd.DataFrame:
    
    cache_file = Path(cache_path)
    if cache_file.exists():
        return pd.read_parquet(cache_file)

    ticker_set = set(valid_tickers)
    chunks = []
    
    for chunk in pd.read_csv(
        quandl_csv_path,
        usecols=["ticker", "date", "adj_close"],
        chunksize=500_000,
    ):
        mask = (
            chunk["ticker"].isin(ticker_set)
            & (chunk["date"] >= start_date)
            & (chunk["date"] <= end_date)
        )
        chunks.append(chunk.loc[mask])

    filtered_df = pd.concat(chunks, ignore_index=True)
    filtered_df["date"] = pd.to_datetime(filtered_df["date"])
    filtered_df = filtered_df.drop_duplicates(subset=["date", "ticker"])

    prices_df = (
        filtered_df.pivot(index="date", columns="ticker", values="adj_close")
        .sort_index()
        .astype("float32")
    )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    prices_df.to_parquet(cache_file)

    return prices_df

if __name__ == "__main__":
    # import config variables
    with open("configs/config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    
    csv_file = "data/raw/S&P_500_Historical-Components_27-11-2026.csv"

    binary_matrix = create_sp500_binary_matrix(
        csv_path=csv_file,
        start_date=config["data"]["start_date"],
        end_date=config["data"]["end_date"],
    )

    print(f"binary matrix succesfull generated: {binary_matrix.shape}")

    prices_df = load_quandl_prices(
        quandl_csv_path="data/raw/WIKI_PRICES.csv",
        valid_tickers=binary_matrix.columns.tolist(),
    )
    print(f"course matrix loaded: {prices_df.shape}")