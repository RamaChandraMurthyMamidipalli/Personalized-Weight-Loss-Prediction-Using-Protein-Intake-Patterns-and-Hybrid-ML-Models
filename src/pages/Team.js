import React from "react";

export default function Team() {
  const members = [
    { name: "Shaik Rafi", role: "Assistant Proffessor" },
    { name: "Bulusu V S Sri Sai Praneeth", role: "Student Researcher" },
    { name: "P Venkata Sri Nag", role: "Student Researcher" },
    { name: "T Nikhil Sireesh", role: "Student Researcher" },
    { name: "S Aswartha Harshitha", role: "Student Researcher" },
  ];

  return (
    <div className="page">
      <h1>Our Research Team</h1>

      <h2>Mentor</h2>
      <p>
        <b>Dr. Boddu L V Siva Rama Krishna</b><br />
        Assistant Professor, Department of Computer Science and Engineering,<br />
        SRM University - AP
      </p>

      <h2 style={{ marginTop: "30px" }}>Team Members</h2>
      <div className="team-grid">
        {members.map((m, index) => (
          <div className="team-card" key={index}>
            <h4>{m.name}</h4>
            <p>{m.role}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
