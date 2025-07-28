import { Direction, type SnakeBoardState } from "../snake/SnakeGame";
import type { Point } from "../types";

export enum Token {
  CLS = 0,
  EMPTY = 1,
  FOOD = 2,
  WALL = 3,
  BODY_TAIL = 4,
  BODY_NEAR_TAIL = 5,
  BODY_MIDDLE = 6,
  HEAD_UP = 7,
  HEAD_DOWN = 8,
  HEAD_LEFT = 9,
  HEAD_RIGHT = 10,
}
export const VOCABULARY_SIZE = Object.keys(Token).length; // 11 tokens

const INTERPOLATIONS = [
  {
    start: 1,
    end: 1,
  },
  {
    start: 2,
    end: 3,
  },
  {
    start: 4,
    end: Infinity,
  },
];

interface Ring {
  radius: number;
  tokens: {
    position: Point;
    token: Token;
  }[];
}

function getRings(gameState: SnakeBoardState, start: number, end: number) {
  const head = gameState.body[0];
  const lastRadius = Math.min(end, Math.max(gameState.width, gameState.height));
  const rings: Ring[] = [];
  for (let r = start; r <= lastRadius; r++) {
    const tokens: { position: Point; token: Token }[] = [];
    const sideLen = 2 * r;
    for (let i = 0; i < 4 * sideLen; i++) {
      const relativeCoordinate = ringIndexToRelativeCoordinate(r, i);
      const absoluteCoordinate: Point = {
        x: head.x + relativeCoordinate.x,
        y: head.y + relativeCoordinate.y,
      };
      const token = getTokenAtCoordinate(gameState, absoluteCoordinate);
      tokens.push({ position: absoluteCoordinate, token });
    }
    rings.push({ radius: r, tokens });
  }
  return rings;
}

function compressRing(ring: Token[], size: number): Token[] {
  const smallerRing: Token[] = Array.from({ length: size }, () => Token.EMPTY);
  return interpolateRings(
    [smallerRing, ring].map((tokens) => {
      return {
        tokens: tokens.map((token) => ({
          position: { x: NaN, y: NaN },
          token,
        })),
        radius: NaN,
      };
    })
  );
}

/**
 * Accepts an array of rings from closest to farthest from the snake head.
 * Returns a single ring with the size of the smallest ring and the tokens from closest to farthest.
 */
function interpolateRings(rings: Ring[]): Token[] {
  if (!rings[0]) {
    throw new Error("No rings to interpolate");
  }
  const smallestRing = rings[0];
  const tokens = smallestRing.tokens.map((token, index) => {
    // Otherwise, find the closest token in the next ring
    return rings.reduce((token, ring, ringIndex) => {
      if (token === Token.FOOD) {
        return token;
      }
      const multiplier = ring.tokens.length / smallestRing.tokens.length;
      const rangeStart = Math.floor(index * multiplier);
      const rangeEnd = Math.ceil((index + 1) * multiplier);
      const range = ring.tokens.slice(rangeStart, rangeEnd).map((t) => t.token);
      const newToken =
        [token, ...range].find((t) => t === Token.FOOD) ??
        [token, ...range].find((t) => t === Token.BODY_TAIL) ??
        [token, ...range].find((t) => t === Token.BODY_NEAR_TAIL) ??
        [token, ...range].find((t) => t === Token.BODY_MIDDLE) ??
        [token, ...range].find((t) => t !== Token.EMPTY) ??
        token;
      // console.log({
      //   ringLength: ring.tokens.length,
      //   smallestRingLength: smallestRing.tokens.length,
      //   ringIndex,
      //   index,
      //   multiplier,
      //   rangeStart,
      //   rangeEnd,
      //   rangeLength: range.length,
      //   food: range.find((t) => t === Token.FOOD),
      //   bodyTail: range.find((t) => t === Token.BODY_TAIL),
      //   bodyNearTail: range.find((t) => t === Token.BODY_NEAR_TAIL),
      //   bodyMiddle: range.find((t) => t === Token.BODY_MIDDLE),
      //   notEmpty: range.find((t) => t !== Token.EMPTY),
      //   token: Token[token],
      //   newToken,
      // });
      return newToken;
    }, Token.EMPTY);
  });
  return tokens;
}

function ringIndexToRelativeCoordinate(r: number, i: number): Point {
  const sideLen = 2 * r;
  const side = Math.floor(i / sideLen);
  const t = i % sideLen;
  switch (side) {
    case 0:
      return { x: -r + t, y: -r }; // bottom
    case 1:
      return { x: r, y: -r + t }; // right
    case 2:
      return { x: r - t, y: r }; // top
    case 3:
      return { x: -r, y: r - t }; // left
    default:
      throw new Error("index out of range");
  }
}

function getTokenAtCoordinate(
  gameState: SnakeBoardState,
  { x, y }: Point
): Token {
  if (
    x <= 0 ||
    x >= gameState.width - 1 ||
    y <= 0 ||
    y >= gameState.height - 1
  ) {
    return Token.WALL;
  }
  if (gameState.food.x === x && gameState.food.y === y) {
    return Token.FOOD;
  }
  const head = gameState.body[0];
  if (head.x === x && head.y === y) {
    switch (gameState.direction) {
      case Direction.UP:
        return Token.HEAD_UP;
      case Direction.DOWN:
        return Token.HEAD_DOWN;
      case Direction.LEFT:
        return Token.HEAD_LEFT;
      case Direction.RIGHT:
        return Token.HEAD_RIGHT;
    }
  }
  const tail = gameState.body.findIndex(
    (segment, index) => segment.x === x && segment.y === y && index > 0
  );
  if (tail === gameState.body.length - 1) {
    return Token.BODY_TAIL;
  }
  if (tail > gameState.body.length - 3) {
    return Token.BODY_NEAR_TAIL;
  }
  if (tail > 0) {
    return Token.BODY_MIDDLE;
  }
  return Token.EMPTY;
}

export function gameStateToTokens(gameState: SnakeBoardState): Token[] {
  const objectTokens = INTERPOLATIONS.map(({ start, end }) =>
    interpolateRings(getRings(gameState, start, end))
  ).flatMap((tokens) => compressRing(tokens, 8));
  return [
    Token.CLS,
    getTokenAtCoordinate(gameState, gameState.body[0]), // head token
    ...objectTokens, // body and food tokens
  ];
}

export function distance(a: Point, b: Point): number {
  return Math.sqrt(Math.pow(a.x - b.x, 2) + Math.pow(a.y - b.y, 2));
}

export function test(gameState: SnakeBoardState) {
  // for (let y = 0; y < gameState.height; y++) {
  //   for (let x = 0; x < gameState.width; x++) {
  //     const token = getTokenAtCoordinate(gameState, { x, y });
  //     console.log(`Token at (${x}, ${y}):`, Token[token]);
  //   }
  // }
  console.log(
    INTERPOLATIONS.slice(2, 3)
      .map(({ start, end }) =>
        interpolateRings(getRings(gameState, start, end))
      )
      .map((tokens) =>
        Object.fromEntries(
          Object.entries(
            compressRing(tokens, 8).map((t) => Token[t])
            // tokens.map((t) => Token[t])
            //
          )
        )
      )
  );
}
