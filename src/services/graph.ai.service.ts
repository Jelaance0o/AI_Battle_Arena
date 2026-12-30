import { HumanMessage } from "@langchain/core/messages";
import {
  StateSchema,
  MessagesValue,
  ReducedValue,
  StateGraph,
  START,
  END,
} from "@langchain/langgraph";
import type { GraphNode } from "@langchain/langgraph";
import z from "zod"
import { coheremodel, geminimodel, groqmodel } from "./models.services.js";
import { createAgent , providerStrategy } from "langchain";


const State = new StateSchema({
  messages: MessagesValue,
  solution_1: new ReducedValue(z.string().default(""), {
    reducer: (current, next) => {
      return next;
    },
  }),
  solution_2: new ReducedValue(z.string().default(""), {
    reducer: (current, next) => {
      return next;
    },
  }),

  judge_recommendation: new ReducedValue(z.object().default({
      solution_1_score: 0,
      solution_2_score: 0,
    }),
    {
      reducer: (current, next) => {
        return next;
      },
    },
  ),
});

const solutionNode:GraphNode<typeof State> = async(state:typeof State)=>{
    // console.log("STATE:", state);

    const [groq_solution , gemini_solution]= await Promise.all([
        groqmodel.invoke(state.messages[0].content),
        geminimodel.invoke(state.messages[0].content),
    ])
    // console.log("Groq:", groq_solution.content);
    // console.log("Gemini:", gemini_solution.content);
    // console.log("Both models completed");
return {
  solution_1: groq_solution.content,
  solution_2: gemini_solution.content,
};
}
const judgeNode:GraphNode<typeof State> = async(state:typeof State)=>{
    const {solution_1 , solution_2} = state;
    const judge = createAgent({
        model: coheremodel,
        tools:[],
        responseFormat:providerStrategy(z.object({
            solution_1_score:z.number().min(0).max(10),
            solution_2_score:z.number().min(0).max(10)
        })
        )    })

    const judgeResponse = await judge.invoke({
        messages: [
            new HumanMessage(`You are a judge taked with the evaluting the following two solutions for the question: "${state.messages[0].content}".The first solution is: "${solution_1}". The second solution is: "${solution_2}". Please provide a score between 0 and 10 for each solution, where 0 is the worst and 10 is the best and fully addresses the problem. `)
        ]
    })
    const result = judgeResponse.structuredResponse;
    return {
        judge_recommendation: result
    };
}
const graph = new StateGraph(State)
.addNode("solution" , solutionNode)
.addNode("judge" , judgeNode)
.addEdge(START , "solution")
.addEdge("solution", "judge")
.addEdge("judge", END)
.compile()

export default async function(userMessage:String){
    const result = await graph.invoke({
        messages:[
            new HumanMessage(userMessage)
        ]
    })
    console.log("GRAPH RESULT: ", result )
    return {
      solution_1: result.solution_1,
      solution_2: result.solution_2,
    };
}