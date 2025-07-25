import AI, { Action } from "./ai";
import { gameStateToTokens, test, Token } from "./ai/utils";
import sleep from "./sleep";
import printGameState from "./snake/printGameState";
import SnakeGame, { Direction } from "./snake/SnakeGame";

const ai = new AI();
const BOARD_SIZE = { width: 8, height: 8 };

let episode = 0;
let maxScore = 0;
let averageScore = 0; // rolling average of the last 10 episodes
let maxEpoch = 0;
while (true) {
  const game = new SnakeGame({
    boardSize: BOARD_SIZE,
  });
  let previousScore = game.getState().body.length - 2;
  while (!game.getState().collision) {
    const tokens = gameStateToTokens(game.getState());
    const action = await ai.infer(tokens);
    game.move(
      {
        [Action.UP]: Direction.UP,
        [Action.DOWN]: Direction.DOWN,
        [Action.LEFT]: Direction.LEFT,
        [Action.RIGHT]: Direction.RIGHT,
      }[action]
    );
    const scored = game.getState().body.length > previousScore;
    const reward = game.getState().collision ? -1 : scored ? 1 : 0;
    ai.addStep(tokens, action, reward);
    previousScore = game.getState().body.length - 2;
    printGameState(game.getState());
    console.log(
      averageScore.toFixed(2),
      "\t",
      maxScore,
      "\t",
      maxEpoch,
      "\t",
      episode
    );

    // console.log({
    //   score: previousScore,
    //   action: Action[action],
    //   reward,
    // });
    // await sleep(500);
  }

  maxEpoch = Math.max(maxEpoch, game.getState().epoch);
  maxScore = Math.max(maxScore, previousScore);
  averageScore = (averageScore * 49 + previousScore) / 50;
  // if (episode % 10 === 0) {
  //   console.clear();
  //   console.log(
  //     averageScore.toFixed(2),
  //     "\t",
  //     maxScore,
  //     "\t",
  //     maxEpoch,
  //     "\t",
  //     episode
  //   );
  // }
  episode++;
  await ai.train();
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
