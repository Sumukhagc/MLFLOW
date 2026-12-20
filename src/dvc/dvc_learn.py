import pandas as pd
import os
def main():
    data = {
        "Name": ["n1", "n2", "n3"],
        "Age": [10, 20, 30],
        "City": ["New York", "New Jersey", "Atlanta"],
    }
    df = pd.DataFrame(data)
    df[len(df.index)] = ['n4',"40","NY"]
    os.makedirs("../../data", exist_ok=True)
    filename = "sample.csv"
    filepath = os.path.join("../../data", filename)
    df.to_csv(filepath, index=False)

if __name__ == "__main__":
    main()



