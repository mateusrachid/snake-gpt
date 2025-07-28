import z from "zod";
import AI, { Action } from "./ai";
import { distance, gameStateToTokens, test, Token } from "./ai/utils";
import sleep from "./sleep";
import printGameState from "./snake/printGameState";
import SnakeGame, { Direction } from "./snake/SnakeGame";
import fs from "fs";

const TRAIN = false;

const ai = new AI();
const BOARD_SIZE = { width: 11, height: 11 };

let episode = 0;
let maxScore = 0;
let averageScore = 1;
let maxEpoch = 0;
let averageEpoch = 0;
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
      console.log(previousScore, reward);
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

  maxEpoch = Math.max(maxEpoch, game.getState().epoch);
  maxScore = Math.max(maxScore, previousScore);
  averageScore = (averageScore * 19 + previousScore) / 20;
  averageScore = alpha * previousScore + (1 - alpha) * averageScore;
  averageEpoch = (averageEpoch * 19 + game.getState().epoch) / 20;
  console.clear();
  console.log({
    averageScore: averageScore.toFixed(2),
    maxScore,
    averageEpoch: averageEpoch.toFixed(1),
    maxEpoch,
    episode,
    previousScore,
    epoch: game.getState().epoch,
  });
  episode++;
  if (TRAIN) {
    await ai.train();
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
