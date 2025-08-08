import z from "zod";
import AI, { Action } from "./ai";
import { distance, gameStateToTokens, test, Token } from "./ai/utils";
import sleep from "./sleep";
import printGameState from "./snake/printGameState";
import SnakeGame, { Direction } from "./snake/SnakeGame";
import fs from "fs";

const TRAIN = false;

const ai = new AI();
const BOARD_SIZE = { width: 15, height: 15 };

let episode = 0;
let maxScore = 0;
let averageScore = 1;
let maxSteps = 0;
let averageSteps = 0;
const alpha = 0.00001; // smoothing factor for the average score
function getScore(game: SnakeGame) {
  return game.getState().body.length - 2;
}
while (true) {
  const game = new SnakeGame({
    boardSize: BOARD_SIZE,
  });
  let previousScore = getScore(game);
  let epochsSinceLastFood = 0;
  while (!game.getState().collision) {
    const tokens = gameStateToTokens(game.getState());
    const inference = await ai.infer(tokens, TRAIN);
    game.move(
      {
        [Action.UP]: Direction.UP,
        [Action.DOWN]: Direction.DOWN,
        [Action.LEFT]: Direction.LEFT,
        [Action.RIGHT]: Direction.RIGHT,
      }[inference.action]
    );
    const scored = getScore(game) > previousScore;
    if (scored) {
      epochsSinceLastFood = 0;
    } else {
      epochsSinceLastFood++;
    }
    const distanceToFood = distance(
      game.getState().food,
      game.getState().body[0]
    );
    const distanceReward =
      1 - distanceToFood / ((BOARD_SIZE.width + BOARD_SIZE.height) / 2 - 1);
    const reward = game.getState().collision
      ? -1 + (1.1 ** previousScore - 1) / 2
      : scored
      ? 1.1 ** previousScore
      : ((1 - distanceReward) * -1 + 0.9) / 100 / epochsSinceLastFood ** 1.1;
    ai.addStep(tokens, inference, reward);
    previousScore = getScore(game);

    if (!TRAIN) {
      printGameState(game.getState());
      console.log({
        score: previousScore,
        steps: game.getState().epoch,
        reward,
      });
      await sleep(250);
    }

    // console.log(
    //   averageScore.toFixed(2),
    //   "\t",
    //   maxScore,
    //   "\t",
    //   maxEpoch,
    //   "\t",
    //   episode
    // );

    // console.log({
    //   score: previousScore,
    //   action: Action[action],
    //   reward,
    // });
    // await sleep(500);
  }

  maxSteps = Math.max(maxSteps, game.getState().epoch);
  maxScore = Math.max(maxScore, previousScore);
  averageScore = (averageScore * 19 + previousScore) / 20;
  averageScore = alpha * previousScore + (1 - alpha) * averageScore;
  averageSteps = (averageSteps * 19 + game.getState().epoch) / 20;
  episode++;
  if (TRAIN) {
    console.clear();
    console.log({
      averageScore: averageScore.toFixed(2),
      maxScore,
      averageSteps: averageSteps.toFixed(1),
      maxSteps,
      episode,
      previousScore,
      steps: game.getState().epoch,
    });
    await ai.train();
  } else {
    await sleep(1000);
  }
}

// const state = game.getState();
// // body in a spiral
// state.body = [
//   { x: 1 + 2, y: 1 + 2 },
//   { x: 2 + 2, y: 1 + 2 },
//   { x: 3 + 2, y: 1 + 2 },
//   { x: 4 + 2, y: 1 + 2 },
//   { x: 5 + 2, y: 1 + 2 },
//   { x: 5 + 2, y: 2 + 2 },
//   { x: 5 + 2, y: 3 + 2 },
//   { x: 5 + 2, y: 4 + 2 },
//   { x: 5 + 2, y: 5 + 2 },
//   { x: 4 + 2, y: 5 + 2 },
//   { x: 3 + 2, y: 5 + 2 },
// ];
// state.food = { x: 3, y: 8 };
// printGameState(state);
// test(state);
