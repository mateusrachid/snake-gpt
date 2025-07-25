import type { Point, Size } from "../types";
import { Direction, type SnakeBoardState } from "./SnakeGame";

const WALL = "██";
const FOOD = "🍎";
const BODY = "■ ";
const HEAD_UP = "▲ ";
const HEAD_DOWN = "▼ ";
const HEAD_LEFT = "◀ ";
const HEAD_RIGHT = "▶ ";
const EMPTY = "  ";

const HEAD_BY_DIRECTION: Record<Direction, string> = {
  [Direction.UP]: HEAD_UP,
  [Direction.DOWN]: HEAD_DOWN,
  [Direction.LEFT]: HEAD_LEFT,
  [Direction.RIGHT]: HEAD_RIGHT,
};

export default function printGameState(gameState: SnakeBoardState): void {
  console.clear();
  console.log(gameStateToString(gameState));
}

function gameStateToString(gameState: SnakeBoardState): string {
  const buffer: string[][] /* [y][x] */ = Array.from(
    { length: gameState.height },
    () => Array.from({ length: gameState.width }, () => EMPTY)
  );
  const set = ({ x, y }: Point, value: string) => {
    if (x < 0 || x >= gameState.width || y < 0 || y >= gameState.height) {
      throw new Error(`Invalid coordinates: (${x}, ${y})`);
    }
    buffer[y]![x] = value;
  };

  getWalls(gameState).forEach((point) => set(point, WALL));
  const { body, food, direction } = gameState;
  set(body[0], HEAD_BY_DIRECTION[direction]);
  body.slice(1).forEach((point) => set(point, BODY));
  set(food, FOOD);
  return buffer.map((row) => row.join("")).join("\n");
}

function getWalls({ width, height }: Size): Point[] {
  const walls: Point[] = [];
  for (let x = 0; x < width; x++) {
    walls.push({ x, y: 0 }, { x, y: height - 1 });
  }
  for (let y = 0; y < height; y++) {
    walls.push({ x: 0, y }, { x: width - 1, y });
  }
  return walls;
}
