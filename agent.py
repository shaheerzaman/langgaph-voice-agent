from dotenv import load_dotenv

from livekit import agents, rtc
from livekit.agents import AgentServer,AgentSession, Agent, room_io
from livekit.plugins import noise_cancellation, silero, langchain, cartesia, deepgram, bey
from livekit.plugins.turn_detector.multilingual import MultilingualModel

from graph import create_workflow # our compile langgraph app

load_dotenv(".env.local")


class InterviewAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=""""You are a professional interviewer conducting a job interview.
            The LangGraph workflow will drive the conversation flow. "
            Simply speak the questions and responses as they come from the graph. "
            Be conversational, professional, and helpful throughout the interview process.""",
        )

server = AgentServer()

@server.rtc_session(agent_name="my-agent")
async def my_agent(ctx: agents.JobContext):
    interview_workflow = create_workflow()
    lg_llm = langchain.LLMAdapter(graph=interview_workflow)
    session = AgentSession(
        stt="deepgram/nova-3:multi",
        llm=lg_llm, # <-- use the adapter here instead of openai.LLM
        # llm="openai/gpt-4.1-mini",
        tts="cartesia/sonic-3:9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )
    
    avatar = bey.AvatarSession(
        avatar_id="694c83e2-8895-4a98-bd16-56332ca3f449" # ID of the Beyond Presence avatar to use
    )
    await avatar.start(session, room=ctx.room)

    await session.start(
        room=ctx.room,
        agent=InterviewAgent(),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: noise_cancellation.BVCTelephony() if params.participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP else noise_cancellation.BVC(),
            ),
        ),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)