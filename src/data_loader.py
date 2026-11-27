import pandas as pd
import yaml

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

if __name__ == "__main__":
    # import config variables
    with open("configs/config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    
    csv_file = "data/S&P_500_Historical-Components_27-11-2026.csv"

    binary_matrix = create_sp500_binary_matrix(
        csv_path=csv_file,
        start_date=config["data"]["start_date"],
        end_date=config["data"]["end_date"],
    )

    print(f"binary matrix succesfull generated: {binary_matrix.shape}")