import os
from pathlib import Path
import trainSnakeEvoTools as trainSnakeEvoTools
import pickle
import random
import sys

_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

import classe
import copy
import json
import numpy as np

allModel = []
for (dirpath, dirnames, filenames) in os.walk("./model"):
    allModel.extend(f for f in filenames if f.endswith(".pkl"))
    break

ui = trainSnakeEvoTools.snakeGame.UI()

game = None

def handleModelChoice(name : str):
    global previousData
    global ui
    global game
    with open("./model/"+name, "rb") as file:
        network : classe.Networks = pickle.load(file)
    
    with open("./model/trainedData.json","r") as file:
        data : dict= json.load(file)
    gameSize = int(data[name.split("_")[1]]["gameSize"])

    game = trainSnakeEvoTools.snakeGame.Game(gameSize)
    previousData = []

    def updateGrid():
        global previousData
        global game
        Networkinput = []
        result = network.forward(np.array([trainSnakeEvoTools.trainSnakeEvo.generateInput(game.getGrid(),game.snake)]))[0]
        supervisedResult = trainSnakeEvoTools.trainSnakeEvo.superviseAnswer(game.size,game.snake,result,previousData)
        answerIndex = random.choice(trainSnakeEvoTools.trainSnakeEvo.getAllMaxIndex(supervisedResult))
        
        if(answerIndex == 0):
            game.directionY = -1
            game.directionX = 0
        elif(answerIndex == 1):
            game.directionY = 1
            game.directionX = 0
        elif(answerIndex == 2):
            game.directionX = -1
            game.directionY = 0
        elif(answerIndex == 3):
            game.directionX = 1
            game.directionY = 0
        game.update()
        previousData.append({
            "snake":copy.deepcopy(game.snake),
            "index":answerIndex,
            "fruit" : copy.deepcopy(game.fruit),
            "forbidden" : None,
            "original" : True,
            "result" : copy.deepcopy(supervisedResult)
        })
        if(game.checkState() == False):
            previousData.pop()
            game.snake = previousData[-1]["snake"]
            game.fruit = previousData[-1]["fruit"]
            possibility = trainSnakeEvoTools.trainSnakeEvo.exploreEveryPossibility(game,previousData,len(previousData),True)
            for data in possibility:
                print(data)
            return "GameOver"
        ui.grid = game.getGrid()
        ui.head = game.snake[-1]
    
    def replayGame():
        global game
        global ui
        game = trainSnakeEvoTools.snakeGame.Game(gameSize)
        ui.grid = game.getGrid()
    
    ui.startGame(game.getGrid(),False,updateGrid=updateGrid,replayGame=replayGame)
        

ui.startChoosingModel(allModel,handleModelChoice)