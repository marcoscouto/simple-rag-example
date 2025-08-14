import { ChatPromptTemplate } from "@langchain/core/prompts";
import {
  ChatGoogleGenerativeAI,
  GoogleGenerativeAIEmbeddings,
} from "@langchain/google-genai";
import dotenv from "dotenv";
import fs from "fs";
import { glob } from "glob";
import { createStuffDocumentsChain } from "langchain/chains/combine_documents";
import { createRetrievalChain } from "langchain/chains/retrieval";
import { Document } from "langchain/document";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import readline from "readline";

import path from "path";

async function main() {
  dotenv.config();

  const llm = new ChatGoogleGenerativeAI({
    model: "gemini-2.5-flash",
    temperature: 0.3,
  });

  // 2. Gemini Embeddings
  // Embeddings are numerical representations of data (like texts, images, audios) as vectors that preserve the meaning or semantics of the content.
  // They transform complex information into arrays of numbers, allowing computers to compare and process this information mathematically.
  const embeddings = new GoogleGenerativeAIEmbeddings({
    model: "text-embedding-004",
  });

  // 3. Function to load all .md files from a folder
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 100,
  });

  async function loadDocsIntoChunks(baseDir) {
    const files = glob.sync(`${baseDir}/**/*.md`);
    const chunkDocs = [];

    for (const file of files) {
      const splitPath = path.dirname(file).split("/");
      const type = splitPath[splitPath.length - 1];
      const content = fs.readFileSync(file, "utf8");
      const doc = new Document({
        pageContent: content,
        metadata: { source: file, type: type },
      });
      const chunks = await splitter.splitDocuments([doc]);
      chunkDocs.push(...chunks);
    }
    return chunkDocs;
  }

  // 4. Load the .md files
  const baseDir = path.resolve("./docs");
  const docs = await loadDocsIntoChunks(baseDir);

  console.log(`📄 Loaded ${docs.length} .md files`);

  // 5. Create vector database
  // A vector database is a type of database specialized in storing and searching numerical vectors
  // instead of traditional data like text, numbers, or dates. It is the foundation for AI applications
  // that use embeddings, such as RAG, semantic search, recommendation, and similarity analysis.
  const vectorDB = await MemoryVectorStore.fromDocuments(docs, embeddings, {
    collectionName: "collection_default",
  });

  // 6. Create the prompt template
  const prompt = ChatPromptTemplate.fromTemplate(`
    You are an assistant knowledgeable about employees, companies, contracts, and products,
    and you will help the user with questions on these topics.
    
    A prior context will be provided below to allow you to give more accurate answers.

    Context: {context}
    Question: {input}
    
    Answer:`);

  // 7. Create document chain
  const documentChain = await createStuffDocumentsChain({
    llm,
    prompt,
  });

  // 8. Create retrieval chain
  const retrievalChain = await createRetrievalChain({
    combineDocsChain: documentChain,
    retriever: vectorDB.asRetriever({
      k: 5, // number of documents to retrieve
    }),
  });

  // 9. Add readline for input
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  // Function to ask a question
  const askQuestion = (question) => {
    return new Promise((resolve) => {
      rl.question(question, resolve);
    });
  };

  // 10. Simple chat loop
  console.log("Chat started! Type 'exit' to quit.\n");

  for (;;) {
    const question = await askQuestion("Question: ");

    if (question.toLowerCase() === "exit") {
      console.log("Chat ended!");
      break;
    }

    if (question.trim()) {
      try {
        const answer = await retrievalChain.invoke({ input: question });
        console.log("Answer:", answer.answer);
        console.log("");
      } catch (error) {
        console.error("Error:", error.message);
      }
    }
  }

  rl.close();
}

main();
