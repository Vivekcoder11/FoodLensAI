from sqlalchemy import create_engine, Integer, String, Text, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from .config import DATABASE_URL
import json
from datetime import datetime, timezone

class Base(DeclarativeBase):
    pass

class Meal(Base):
    __tablename__ = 'meals'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[str] = mapped_column(String(40))
    payload: Mapped[str] = mapped_column(Text)

class Store:
    def __init__(self, url=DATABASE_URL):
        self.engine = create_engine(url, connect_args={'check_same_thread': False} if url.startswith('sqlite') else {}, pool_pre_ping=True)
        self.Session = sessionmaker(self.engine)

    def initialize(self):
        Base.metadata.create_all(self.engine)

    def save(self, payload):
        with self.Session.begin() as session:
            meal = Meal(created_at=datetime.now(timezone.utc).isoformat(), payload=json.dumps(payload))
            session.add(meal)
            session.flush()
            return {'id': meal.id, 'created_at': meal.created_at, **payload}

    def list(self, limit):
        with self.Session() as session:
            meals = session.scalars(select(Meal).order_by(Meal.id.desc()).limit(limit)).all()
            return [{'id': m.id, 'created_at': m.created_at, **json.loads(m.payload)} for m in meals]

    def delete(self, meal_id):
        with self.Session.begin() as session:
            meal = session.get(Meal, meal_id)
            if meal is None:
                return False
            session.delete(meal)
            return True
