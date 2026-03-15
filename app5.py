import os
import streamlit as st
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent
from operator import add
import traceback

api_key = "....api key here"

if not api_key:
    st.warning("⚠ Please set GROQ_API_KEY in environment variables.")
    st.stop()



planner_model = ChatGroq (
    model_name = "llama-3.1-8b-instant",
    temperature= 0, 
    api_key = api_key
)

content_model = ChatGroq(
    model_name  ="llama-3.1-8b-instant", 
    temperature=0.3, 
    api_key = api_key
)

question_model = ChatGroq(
    model_name  ="llama-3.1-8b-instant", 
    temperature=0.7, 
    api_key = api_key
)
review_model = ChatGroq(
    model_name  ="llama-3.1-8b-instant",
    temperature=0.3,
    api_key = api_key
)

class ExamState(TypedDict): 
    query : str
    messages : Annotated[list , add]
    response: str


@tool 
def syllabus_parser_tool(query:str) -> str:
    """Extract key learning objectives from syllabus topic"""
    prompt = f"""
    Extract important subtopics and learning objectives
    Syllabus Topic: 
    {query}
    """
    response = planner_model.invoke(prompt)
    return response.content
@tool 
def study_content_tool(topic:str) -> str:
    """Generate study notes aligned with syllabus"""
    prompt = f"""
    Create detailed study material for exam preparation. 
    Topic: 
    {topic}
    Include: 
    -explanation 
    -examples
    -key formulas 
    -important points
    """
    response = content_model.invoke(prompt)
    return response.content
@tool
def exam_question_tool(content: str) -> str:
    """Generate exam questions based on study content"""
    prompt = f"""
    Generate exam preparation questions.
    Content: 
    {content}
    Include: 
    -MCQ
    -Short Answer
    -Long Answer"""
    response = question_model.invoke(prompt)
    return response.content
@tool
def reviewer_tool(material : str)->str:
    """Improve exam preparation material"""
    prompt = f"""
    Improve this exam preparation material.
    Material: 
    {material}
    Ensure : 
    -Syllabus Alignment
    -Clarity
    -Exam Relevance
    """
    response = review_model.invoke(prompt)
    return response.content
tools = [
    syllabus_parser_tool, 
    study_content_tool,
    exam_question_tool, 
    reviewer_tool
]


#langgraph node 
def generate_response_node(state: ExamState) -> ExamState:
    agent = create_react_agent(
        model = planner_model, 
        tools= tools
    )
    response = agent.invoke(
        {"messages": state["messages"]}
    )
    if "messages" in response: 
        final_msg = response["messages"][-1]
        text = final_msg.content
    else: 
        text = str(response)
    return {
        **state, 
        "response": text, 
        "messages": state["messages"] + [AIMessage(content=text)]
    }
def build_graph(): 
    graph = StateGraph(ExamState)
    graph.add_node("agent", generate_response_node)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    return graph.compile()
workflow = build_graph()


# streamlit ui
st.title("AI Syllabus Alignment Exam Prep Generator")
st.write(
    "Generate **syllabus aligned study notes and exam questions using AI agents**."
)
if "history" not in st.session_state: 
    st.session_state.history = []
topic = st.text_area(
    "Enter syllabus topic",
    placeholder="Example : Machine Learning - Linear Regression"
)
if st.button("Generate"):
    with st.spinner("AI agents working.."):
        prompt = f"""
        You are an AI exam preparation assistant.
        Steps: 
        1.Use syllabus_parser_tool
        2.Use study_content_tool
        3.Use exam_question_tool
        4.Use reviewer_tool
        General final exam preparation material.
        Topic: 
        {topic}
        """
    intial_state = {
        "query": topic, 
        "messages": [HumanMessage(content=prompt)],
        "response": ""
    }
    result = workflow.invoke(intial_state)
    answer = result.get("response","")
    st.session_state.history.append({
        "topic": topic, 
        "answer": answer
    })
    st.success("Generated")
    st.subheader("Study Material")
    st.write(answer)
if st.session_state.history:
    st.divider()
    st.subheader("Previous Results")

    for item in reversed(st.session_state.history):
        with st.expander(item['topic']):
            st.write(item['answer'])