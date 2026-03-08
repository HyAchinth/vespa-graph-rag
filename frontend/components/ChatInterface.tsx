"use client";
import React, { useState } from 'react';
import { useChat } from '../hooks/useChat';
import { Send, Cpu, Database, ShieldCheck, Zap } from 'lucide-react';
import { clsx } from 'clsx';

export default function ChatInterface() {
  const [input, setInput] = useState('');
  const { messages, sendMessage, status, currentNode } = useChat();

  const handleSend = () => {
    if (!input.trim()) return;
    sendMessage(input);
    setInput('');
  };

  return (
    <div className="flex flex-col h-screen max-w-4xl mx-auto p-4 bg-slate-50">
      {/* Header */}
      <div className="flex items-center justify-between p-4 bg-white border-b rounded-t-xl shadow-sm">
        <h1 className="text-xl font-bold text-slate-800 flex items-center gap-2">
          <Zap className="text-yellow-500 fill-yellow-500" size={20} />
          Vespa.AI Technical Assistant
        </h1>
        {status && (
          <div className="flex items-center gap-2 text-xs font-medium text-blue-600 animate-pulse">
            {currentNode === 'retrieve' && <Database size={14} />}
            {currentNode === 'generate' && <Cpu size={14} />}
            {currentNode === 'critic' && <ShieldCheck size={14} />}
            {status}
          </div>
        )}
      </div>

      {/* Message Area */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.map((m, i) => (
          <div key={i} className={clsx("flex", m.role === 'user' ? "justify-end" : "justify-start")}>
            <div className={clsx(
              "max-w-[80%] p-4 rounded-2xl shadow-sm",
              m.role === 'user' ? "bg-blue-600 text-white" : "bg-white text-slate-800 border"
            )}>
              <pre className="whitespace-pre-wrap font-sans text-sm">{m.content}</pre>
            </div>
          </div>
        ))}
      </div>

      {/* Input Area */}
      <div className="p-4 bg-white border-t rounded-b-xl shadow-lg">
        <div className="flex gap-2">
          <input
            className="flex-1 p-3 border rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 text-slate-700"
            placeholder="Ask about Vespa rank-profiles, HNSW, or BM25..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSend()}
          />
          <button 
            onClick={handleSend}
            className="p-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors"
          >
            <Send size={20} />
          </button>
        </div>
      </div>
    </div>
  );
}