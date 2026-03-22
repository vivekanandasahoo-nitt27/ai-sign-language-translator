import gradio as gr

def hello(x):
    return "Hello " + x

gr.Interface(fn=hello, inputs="text", outputs="text").launch()