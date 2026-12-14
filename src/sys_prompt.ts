
import "dotenv/config";
import { GoogleGenAI } from "@google/genai";
import { RunnableLambda } from "@langchain/core/runnables";

const ai = new GoogleGenAI({
  apiKey: process.env.GOOGLE_API_KEY,
});

const systemPrompt = `
Отвечай максимум тремя предложениями.
Не используй сложные термины.
`;

const model = RunnableLambda.from(async (question: string) => {
  const response = await ai.interactions.create({
    model: "gemini-3.5-flash-lite",
    system_instruction: systemPrompt,
    input: question,
    store: false,
  });

  return response.output_text;
});

async function main() {
  const question = "Что такое TypeScript?";

  console.log("Вопрос:", question);

  const answer = await model.invoke(question);

  console.log("\nОтвет модели:");
  console.log(answer);
}

main().catch(console.error);
