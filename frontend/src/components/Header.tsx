
import { Cpu, ShoppingBag } from "lucide-react";

export default function Header() {
  return (
    <header className="header">
      <div className="brand">
        <div className="brand-icon">
          <ShoppingBag size={22} />
        </div>
        <div>
          <h1>Reco<span>Lab</span></h1>
          <p>PERSONALIZED COMMERCE INTELLIGENCE</p>
        </div>
      </div>

      <div className="header-status">
        <span className="status-dot" />
        <span>Recommendation API</span>
        <Cpu size={17} />
      </div>
    </header>
  );
}
