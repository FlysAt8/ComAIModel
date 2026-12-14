import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { Document } from "@langchain/core/documents";

import { GoogleGenAI } from "@google/genai";
import { RunnableLambda } from "@langchain/core/runnables";

import "dotenv/config";
import { readFile } from "node:fs/promises";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

const ai = new GoogleGenAI({
  apiKey: process.env.GOOGLE_API_KEY,
});

async function main() {
  const text = await readFile(
    "documents/knowledge.txt",
    "utf-8"
  );

  console.log("Документ загружен.");


  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 300,
    chunkOverlap: 50,
  });

  const chunks = await splitter.splitText(text);

  
  const embeddings = new GoogleGenerativeAIEmbeddings({
    model: "gemini-embedding-001",
  });

  const vectorStore = new MemoryVectorStore(embeddings);

  const documents = chunks.map((chunk, index) =>
    new Document({
      pageContent: chunk,
      metadata: {
        source: "knowledge.txt",
        chunk: index + 1,
      },
    })
  );

  await vectorStore.addDocuments(documents);

  console.log("\nДокументы добавлены в векторное хранилище.");


  const question = "Погода в ЕКБ?";

  const results = await vectorStore.similaritySearch(question, 2);

  const context = results
    .map((doc) => doc.pageContent)
    .join("\n\n");

  const generateAnswer = RunnableLambda.from(
    async (input: { question: string; context: string }) => {
      const response = await ai.interactions.create({
        model: "gemini-3.5-flash-lite",
        system_instruction:
          "Отвечай на вопрос, используя только предоставленный контекст. Если ответа в контексте нет, сообщи об этом.",
        input: `Контекст:\n${input.context}\n\nВопрос: ${input.question}`,
        store: false,
      });

      return response.output_text;
    }
  );

  const answer = await generateAnswer.invoke({
    question,
    context,
  });

  console.log("\nВопрос:", question);
  console.log("\nНайденные фрагменты:");
  results.forEach((doc, index) => {
    console.log(`\nФрагмент ${index + 1}:`);
    console.log(doc.pageContent);
  });

  console.log("\nОтвет Gemini:");
  console.log(answer);
}

main().catch(console.error);
