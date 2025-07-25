import type { Point, Size } from "../types";

export enum Direction {
  UP,
  DOWN,
  LEFT,
  RIGHT,
}

export interface SnakeInitArgs {
  boardSize: Size;
}

export type Body = [Point, ...Point[]];

export interface SnakeBoardState {
  width: number;
  height: number;
  body: Body;
  food: Point;
  direction: Direction;
  collision: boolean;
  epoch: number;
}

export default class SnakeGame {
  width: number;
  height: number;
  body: Body;
  food: Point;
  direction: Direction;
  epoch = 0;

  constructor({ boardSize: { width, height } }: SnakeInitArgs) {
    this.width = width;
    this.height = height;
    this.body = [
      { x: 2, y: 1 },
      { x: 1, y: 1 },
    ];
    this.direction = Direction.RIGHT;
    // this.food = { x: 8, y: 8 };
    this.food = this.randomFood();
  }

  public getState(): SnakeBoardState {
    return {
      width: this.width,
      height: this.height,
      body: this.body,
      food: this.food,
      direction: this.direction,
      collision: this.isCollision(this.body[0], true),
      epoch: this.epoch,
    };
  }

  public move(newDirection = this.direction): void {
    this.direction = this.isOpposite(newDirection)
      ? this.direction
      : newDirection;

    const head = this.body[0];
    const nextHead: Point = SnakeGame.nextHead(head, this.direction);

    const willEat = nextHead.x === this.food.x && nextHead.y === this.food.y;
    this.body = willEat
      ? [nextHead, ...this.body]
      : [nextHead, ...this.body.slice(0, -1)];

    this.food = willEat ? this.randomFood() : this.food;

    this.epoch += 1;
  }

  private isCollision({ x, y }: Point, ignoreHead = false): boolean {
    return (
      x <= 0 ||
      x >= this.width - 1 ||
      y <= 0 ||
      y >= this.height - 1 ||
      this.body
        .slice(ignoreHead ? 1 : 0)
        .some(({ x: sx, y: sy }) => sx === x && sy === y)
    );
  }

  private randomFood(): Point {
    const candidate: Point = {
      x: Math.floor(Math.random() * this.width - 2) + 1,
      y: Math.floor(Math.random() * this.height - 2) + 1,
    };
    return this.isCollision(candidate) ? this.randomFood() : candidate;
  }

  private isOpposite(nextDirection: Direction): boolean {
    const a = nextDirection;
    const b = this.direction;
    return (
      (a === Direction.UP && b === Direction.DOWN) ||
      (a === Direction.DOWN && b === Direction.UP) ||
      (a === Direction.LEFT && b === Direction.RIGHT) ||
      (a === Direction.RIGHT && b === Direction.LEFT)
    );
  }

  private static nextHead(head: Point, direction: Direction): Point {
    return direction === Direction.UP
      ? { x: head.x, y: head.y - 1 }
      : direction === Direction.DOWN
      ? { x: head.x, y: head.y + 1 }
      : direction === Direction.LEFT
      ? { x: head.x - 1, y: head.y }
      : { x: head.x + 1, y: head.y }; // RIGHT
  }
}
