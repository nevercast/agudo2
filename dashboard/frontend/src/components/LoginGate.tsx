import React, { useState } from 'react';
import { api } from '../api';

interface LoginGateProps {
  onAuthenticated: () => void;
}

export const LoginGate: React.FC<LoginGateProps> = ({ onAuthenticated }) => {
  const [passphrase, setPassphrase] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.login(passphrase);
      onAuthenticated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login-screen">
      <form className="login-card" onSubmit={handleSubmit}>
        <div className="brand-mark">
          <span className="brand-tick" />
          <div className="brand-wordmark">
            AGUD<span>O</span>
          </div>
        </div>
        <div className="form-field">
          <label className="form-label" htmlFor="agudo-passphrase">
            Passphrase
          </label>
          <input
            id="agudo-passphrase"
            type="password"
            className="input-control mono"
            value={passphrase}
            onChange={(e) => setPassphrase(e.target.value)}
            autoFocus
          />
        </div>
        {error && <div className="status-bar error">{error}</div>}
        <button type="submit" className="btn-primary" disabled={busy || !passphrase}>
          {busy ? 'Signing In…' : 'Sign In'}
        </button>
      </form>
    </div>
  );
};
