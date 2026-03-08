import { useState, useEffect, useCallback, useRef } from 'react';

interface Message {
  role: string;
  content: string;
}

interface WebSocketData {
  status: string;
  node?: string;
  answer?: string;
  message?: string;
}

export const useChat = () => {
  const [messages, setMessages] = useState<{ role: string; content: string }[]>([]);
  const [status, setStatus] = useState<string>('');
  const [currentNode, setCurrentNode] = useState<string>('');
  const socketRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    // Connect to your FastAPI WebSocket
    socketRef.current = new WebSocket('ws://localhost:8000/ws/chat');

    socketRef.current.onmessage = (event: MessageEvent) => {
      const data = JSON.parse(event.data);

      if (data.status === 'processing') {
        setCurrentNode(data.node);
        setStatus(`Agent is at: ${data.node}...`);
      } else if (data.status === 'complete') {
        setMessages((prev: { role: string; content: string }[]) => [...prev, { role: 'assistant', content: data.answer }]);
        setStatus('');
        setCurrentNode('');
      } else if (data.status === 'error') {
        setStatus('Error: ' + data.message);
      }
    };

    return () => socketRef.current?.close();
  }, []);

  const sendMessage = useCallback((query: string) => {
    if (socketRef.current?.readyState === WebSocket.OPEN) {
      setMessages((prev: any) => [...prev, { role: 'user', content: query }]);
      socketRef.current.send(JSON.stringify({ query }));
      setStatus('Starting Agent...');
    }
  }, []);

  return { messages, sendMessage, status, currentNode };
};