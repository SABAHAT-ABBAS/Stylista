from pydantic import BaseModel, EmailStr, Field


class UserCreate(BaseModel):
    FullName: str = Field(..., min_length=2, max_length=100)
    Email: EmailStr
    Password: str = Field(..., min_length=8, max_length=128)


class UserResponse(BaseModel):
    UserId: int
    FullName: str
    Email: EmailStr

    class Config:
        from_attributes = True


class UserLogin(BaseModel):
    Email: EmailStr
    Password: str