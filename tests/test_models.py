import pytest
from pydantic import ValidationError

from studio_core.models import Job, Project, VoiceProfile


def test_model_defaults_are_independent() -> None:
    one, two = Project(name="one"), Project(name="two")
    one.character_ids.append(two.id)
    assert two.character_ids == []
    assert Job(project_id=one.id).status == "pending"


def test_voice_profile_validation() -> None:
    with pytest.raises(ValidationError):
        VoiceProfile(engine="parler", description="clear", speaker_name="Rohit", seed=-1)
    voice = VoiceProfile(engine="parler", description="clear", speaker_name="Rohit", seed=42)
    assert voice.language == "hi"
    assert VoiceProfile.model_validate_json(voice.model_dump_json()) == voice
    VoiceProfile(
        engine="parler",
        language="hinglish",
        description="clear",
        speaker_name="Rohit",
        seed=42,
    )
    VoiceProfile(
        engine="parler",
        language="en-IN",
        description="clear",
        speaker_name="Mary",
        seed=42,
    )
    with pytest.raises(ValidationError):
        VoiceProfile(
            engine="parler",
            language="fr",
            description="clear",
            speaker_name="Rohit",
            seed=42,
        )
