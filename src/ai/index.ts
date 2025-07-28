import z from "zod";
import type { Token } from "./utils";
import sleep from "../sleep";
import { sl } from "zod/locales";

export enum Action {
  UP = 0,
  DOWN = 1,
  LEFT = 2,
  RIGHT = 3,
}

interface EpisodeStep {
  input: Token[]; // 26 tokens
  action: Action;
  reward: number; // e.g. 0, +1, -1
  logits: number[];
}

interface EpisodePayload {
  gamma: number;
  steps: EpisodeStep[];
}

interface Inference {
  action: Action;
  logits: number[];
}

export default class AI {
  private steps: EpisodeStep[] = [];

  public async infer(input: Token[], sample = true): Promise<Inference> {
    // return Math.floor(Math.random() * 4) as Action; // Placeholder for actual inference logic
    const res = await fetch("http://localhost:8000/act", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input, sample }),
    });
    const data = z
      .object({
        action: z.enum(Action),
        logits: z.array(z.number()),
      })
      .parse(await res.json());
    // console.log({
    //   input,
    //   sample,
    //   result: data,
    // });
    return data;
  }

  public addStep(input: Token[], inference: Inference, reward: number) {
    this.steps.push({ input, reward, ...inference });
  }

  public async train(): Promise<void> {
    // await sleep(100);
    // this.reset();
    // return;
    const payload: EpisodePayload = {
      gamma: 0.99,
      steps: this.steps,
    };
    // if (this.steps.length > 15) {
    //   console.clear();
    //   console.log(
    //     JSON.stringify(
    //       {
    //         ...payload,
    //         steps: payload.steps.map((step) => ({
    //           ...step,
    //           input: `// ${step.input.length} tokens`,
    //         })),
    //       },
    //       null,
    //       2
    //     )
    //   );
    //   process.exit(0);
    // }
    await fetch("http://localhost:8000/train_episode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    this.reset();
  }

  public reset() {
    this.steps = [];
  }
}
