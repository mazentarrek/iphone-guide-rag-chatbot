import chainlit as cl

@cl.on_message
async def handle_message(message: cl.Message) -> None:
    """Handles the message sent by the user"""
    await cl.Message(content = "You said " + message.content ).send() 