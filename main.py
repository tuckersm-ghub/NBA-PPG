#Predict NBA players' PPG for their next game using neural networks
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score


df = pd.read_csv("nba_player_stats_2026.csv")

#Pre-processing
df = df[(df["GP"] >= 50) &(df["MIN"] >= 15) &(df["FGA"] >= 3)]
df = df.sample(frac=1,random_state=42).reset_index(drop=True)
players = df["PLAYER"]
df = df.drop(columns=["PLAYER_ID","TEAM_ID","RANK","PLAYER"]) #Drop irrelevant attributes
df["TEAM"] = df["TEAM"].map({"OKC": 1, "SAS": 2, "DET": 3, "BOS": 4,"DEN": 5, "LAL": 6,
                             "NYK": 7, "CLE": 8, "HOU": 9, "MIN": 10, "ATL": 11, "TOR": 12,
                             "PHI": 13, "ORL": 14, "PHX": 15, "CHA": 16, "MIA": 17, "POR": 18,
                             "LAC": 19, "GSW": 20, "MIL": 21, "CHI": 22, "NOP": 23, "DAL": 24,
                             "MEM": 25, "SAC": 26, "UTA": 27, "BKN": 28, "IND": 29, "WAS": 30}) #2026 regular season rankings based on record according to ESPN
ls = ["MIN","FGM","FGA","FG_PCT","FG3M","FG3A","FG3_PCT","FTM","FTA","FT_PCT","OREB","DREB","REB","AST",
      "STL","BLK","TOV","PF","EFF","AST_TOV","STL_TOV"]

#Model Training and Testing With 10 Fold Cross Validation. Use r^2 to assess how good a model is
dfsplits = np.array_split(df,10)
allpreds = np.zeros(len(df))
r2vals = [0,0,0,0,0,0,0,0,0,0]
for i in range(0,10):
    dftrain = pd.DataFrame()
    for j in range(0,10):
            if i!=j:
                dftrain = pd.concat([dftrain,dfsplits[j]])
    model = MLPRegressor(hidden_layer_sizes=(24,12),random_state=42,max_iter=1000,early_stopping=True)
    X=dftrain.drop(columns=["PTS","GP"])
    Y=dftrain["PTS"]/dftrain["GP"]
    Xtest=dfsplits[i].drop(columns=["PTS","GP"]).copy()
    Ytest=dfsplits[i]["PTS"]/dfsplits[i]["GP"]
    for col in ls:
        train_min = X[col].min()
        train_max = X[col].max()

        X[col] = (X[col] - train_min) / (train_max - train_min)
        Xtest[col] = (Xtest[col] - train_min) / (train_max - train_min)
    model.fit(X,Y)
    pred = model.predict(Xtest)
    r2 = r2_score(Ytest,pred)
    r2vals[i] = r2
    allpreds[dfsplits[i].index.to_numpy()] = pred
    print(f"{r2:.2f}")
print(f"Average r^2: {sum(r2vals)/10:.2f}")
print(f"Standard deviation for r^2 values: {np.std(r2vals):.2f}")

#Retrieve prediction for specific player
player = input("Enter a player:")
playerFound = False
for i,p in enumerate(players):
    if player == p:
        playerFound = True
        print(f"{player}'s predicted points per game: {allpreds[i]:.1f}")
if not playerFound:
    print("Player not found")

#Graphs
x=df["PTS"]/df["GP"]
y=allpreds
m, b = np.polyfit(x, y, 1)

plt.figure()
plt.scatter(x,y)
plt.plot(x, m*x + b,color="red")
plt.xticks([0,5,10,15,20,25,30,35])
plt.yticks([0,5,10,15,20,25,30,35])
plt.xlabel("Current PPG")
plt.ylabel("Predicted Points for Next Game")
plt.title("Current vs Predicted Points in a Game")
plt.savefig("pred_ppg.png")